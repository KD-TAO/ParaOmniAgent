"""DashScope temporary file storage.

Uploads a local file and returns an `oss://` URL that DashScope resolves when
the chat request carries `X-DashScope-OssResourceResolve: enable`.

Limits to be aware of (see the DashScope "temporary file URL" docs):
  * files expire after 48 hours;
  * a URL only works with the model named when it was uploaded;
  * the policy endpoint is limited to 100 QPS per account and model, so one
    policy is fetched and reused for many uploads until shortly before it expires;
  * DashScope recommends your own OSS bucket for production workloads.
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid

import httpx

from ..stopping import StopToken
from .base import ParallelPutMixin

# Refresh the upload policy when it has less than this many seconds left.
_POLICY_MARGIN_SECONDS = 30.0
_REQUEST_SECONDS = 300.0
# The policy is a small JSON document; error bodies are only quoted in messages.
_MAX_POLICY_BYTES = 1 << 20
_MAX_ERROR_BYTES = 4096


class UploadError(RuntimeError):
    pass


class DashScopeTempStore(ParallelPutMixin):
    """Uploads through the temporary-storage endpoints.

    The store closes the HTTP client it creates. A client passed in as `http`
    stays the caller's: close() leaves it open.
    """

    def __init__(
        self,
        api_key: str,
        upload_url: str,
        model: str,
        *,
        max_workers: int = 8,
        http: httpx.Client | None = None,
    ):
        if not api_key:
            raise ValueError("DASHSCOPE_API_KEY is not set")
        self.api_key = api_key
        self.upload_url = upload_url
        self.model = model
        self.max_workers = max_workers
        self._owns_http = http is None
        self._http = http or httpx.Client(timeout=httpx.Timeout(_REQUEST_SECONDS, connect=30.0))
        self._lock = threading.Lock()
        self._policy: dict | None = None
        self._policy_deadline = 0.0

    def close(self) -> None:
        """Close the HTTP client this store created. Safe to call more than once."""
        if self._owns_http:
            self._http.close()

    def put(self, path: str, stop: StopToken | None = None) -> str:
        policy = self._current_policy(stop)
        size_limit = float(policy.get("max_file_size_mb") or 0) * 1024 * 1024
        size = os.path.getsize(path)
        if size_limit and size > size_limit:
            raise UploadError(
                f"{path} is {size / 2**20:.1f} MB, above the {size_limit / 2**20:.0f} MB "
                "upload limit"
            )
        # A random prefix keeps parallel uploads of same-named files apart.
        key = f"{policy['upload_dir']}/{uuid.uuid4().hex[:12]}_{os.path.basename(path)}"
        fields = {
            "OSSAccessKeyId": policy["oss_access_key_id"],
            "Signature": policy["signature"],
            "policy": policy["policy"],
            "x-oss-object-acl": policy["x_oss_object_acl"],
            "x-oss-forbid-overwrite": policy["x_oss_forbid_overwrite"],
            "key": key,
            "success_action_status": "200",
        }
        _check(stop)
        # httpx sends form fields before files; OSS requires `file` last.
        with (
            open(path, "rb") as fh,
            self._http.stream(
                "POST",
                policy["upload_host"],
                data=fields,
                files={"file": (os.path.basename(path), fh)},
                timeout=_timeout(stop),
            ) as response,
        ):
            if response.status_code != 200:
                body = _read(response, _MAX_ERROR_BYTES, stop)
                raise UploadError(
                    f"upload of {path} failed: HTTP {response.status_code} {body[:500]}"
                )
        return f"oss://{key}"

    def _current_policy(self, stop: StopToken | None) -> dict:
        with self._lock:
            # Another upload may have held the lock while the run stopped.
            _check(stop)
            if self._policy is None or time.monotonic() >= self._policy_deadline:
                self._policy = self._fetch_policy(stop)
                lifetime = float(self._policy.get("expire_in_seconds") or 300)
                self._policy_deadline = time.monotonic() + max(
                    0.0, lifetime - _POLICY_MARGIN_SECONDS
                )
            return self._policy

    def _fetch_policy(self, stop: StopToken | None) -> dict:
        _check(stop)
        with self._http.stream(
            "GET",
            self.upload_url,
            params={"action": "getPolicy", "model": self.model},
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            timeout=_timeout(stop),
        ) as response:
            if response.status_code != 200:
                body = _read(response, _MAX_ERROR_BYTES, stop)
                raise UploadError(f"getPolicy failed: HTTP {response.status_code} {body[:500]}")
            text = _read(response, _MAX_POLICY_BYTES, stop)
        try:
            data = json.loads(text).get("data")
        except (ValueError, AttributeError):
            data = None
        if not data:
            raise UploadError(f"getPolicy returned no data: {text[:500]}")
        return data


def _check(stop: StopToken | None) -> None:
    if stop is not None:
        stop.check()


def _timeout(stop: StopToken | None) -> httpx.Timeout:
    """Per-read timeouts that never outlast the run's deadline."""
    seconds = _REQUEST_SECONDS if stop is None else stop.bound(_REQUEST_SECONDS)
    return httpx.Timeout(seconds, connect=min(30.0, seconds))


def _read(response: httpx.Response, limit: int, stop: StopToken | None) -> str:
    """At most `limit` bytes of the body, checking `stop` for every chunk."""
    body = bytearray()
    for chunk in response.iter_bytes():
        _check(stop)
        body += chunk[: limit - len(body)]
        if len(body) >= limit:
            break
    return body.decode("utf-8", errors="replace")
