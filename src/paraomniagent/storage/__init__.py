from .base import MediaStore
from .dashscope_temp import DashScopeTempStore, UploadError
from .inline import Base64Store

MEDIA_STORES = ("dashscope", "base64")


def make_store(kind: str, api_key: str, upload_url: str, model: str) -> MediaStore:
    """Build a media store by name: "dashscope" (temporary URLs) or "base64" (inline)."""
    if kind == "dashscope":
        return DashScopeTempStore(api_key, upload_url, model)
    if kind == "base64":
        return Base64Store()
    raise ValueError(f"unknown media store {kind!r}; choose from {MEDIA_STORES}")


__all__ = [
    "MEDIA_STORES",
    "Base64Store",
    "DashScopeTempStore",
    "MediaStore",
    "UploadError",
    "make_store",
]
