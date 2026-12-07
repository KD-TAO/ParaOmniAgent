"""Reading multipart/form-data as it streams in.

Text fields are kept in memory, within limits; the one file a form may carry is
written straight to a path the caller chose inside the demo's working directory,
so an upload never occupies disk space outside the storage budget.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO

from starlette.requests import ClientDisconnect, Request

try:
    import python_multipart as multipart
    from python_multipart.multipart import parse_options_header
except ModuleNotFoundError:  # older python-multipart releases
    import multipart  # type: ignore[no-redef]
    from multipart.multipart import parse_options_header  # type: ignore[no-redef]

_MAX_HEADER_BYTES = 8192


class FormError(Exception):
    """A form that cannot be accepted; `status` is the HTTP status to answer with."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


@dataclass
class Form:
    fields: dict[str, list[str]] = field(default_factory=dict)
    # The file part's name as the browser sent it (for display only), and its size.
    filename: str | None = None
    file_size: int = 0

    def text(self, name: str) -> str:
        values = self.fields.get(name)
        return values[0].strip() if values else ""

    def getlist(self, name: str) -> list[str]:
        return self.fields.get(name, [])


async def read_form(
    request: Request,
    *,
    file_field: str,
    dest: Path,
    max_body: int,
    max_file: int,
    max_fields: int = 64,
    max_field_bytes: int = 64 << 10,
) -> Form:
    """Parse the request body, writing the `file_field` file to `dest`.

    Raises FormError: 413 for a body over `max_body` or a file over `max_file`
    bytes, 400 for anything malformed. `dest` may be left behind on errors; the
    caller removes the directory it put it in.
    """
    content_type, params = parse_options_header(request.headers.get("content-type", ""))
    boundary = params.get(b"boundary")
    if content_type != b"multipart/form-data" or not boundary:
        raise FormError("Send the form as multipart/form-data.")
    parser = _Parser(file_field, dest, max_file, max_fields, max_field_bytes)
    stream = multipart.MultipartParser(boundary, parser.callbacks())
    received = 0
    try:
        async for chunk in request.stream():
            received += len(chunk)
            if received > max_body:
                raise FormError("The upload is too large.", 413)
            stream.write(chunk)
        stream.finalize()
    except ClientDisconnect as exc:
        raise FormError("The upload was interrupted.") from exc
    except FormError:
        raise
    except Exception as exc:  # the multipart parser's own errors
        raise FormError("The form could not be read.") from exc
    finally:
        parser.close()
    if not parser.complete:
        raise FormError("The form is incomplete.")
    return parser.form


class _Parser:
    """Callbacks for python-multipart's streaming parser."""

    def __init__(
        self, file_field: str, dest: Path, max_file: int, max_fields: int, max_field_bytes: int
    ):
        self.file_field = file_field
        self.dest = dest
        self.max_file = max_file
        self.max_fields = max_fields
        self.max_field_bytes = max_field_bytes
        self.form = Form()
        self.complete = False
        self._file: BinaryIO | None = None
        self._headers: dict[bytes, bytes] = {}
        self._header_field = bytearray()
        self._header_value = bytearray()
        self._header_bytes = 0
        self._name = ""
        self._value: bytearray | None = None
        self._writing = False
        self._fields = 0

    def callbacks(self) -> dict:
        return {
            "on_part_begin": self.part_begin,
            "on_header_field": self.header_field,
            "on_header_value": self.header_value,
            "on_header_end": self.header_end,
            "on_headers_finished": self.headers_finished,
            "on_part_data": self.part_data,
            "on_part_end": self.part_end,
            "on_end": self.end,
        }

    def close(self) -> None:
        if self._file is not None:
            self._file.close()

    def part_begin(self) -> None:
        self._headers = {}
        self._header_bytes = 0

    def header_field(self, data: bytes, start: int, end: int) -> None:
        self._header_field += data[start:end]
        self._count_header(end - start)

    def header_value(self, data: bytes, start: int, end: int) -> None:
        self._header_value += data[start:end]
        self._count_header(end - start)

    def header_end(self) -> None:
        self._headers[bytes(self._header_field).lower()] = bytes(self._header_value)
        self._header_field.clear()
        self._header_value.clear()

    def headers_finished(self) -> None:
        disposition, options = parse_options_header(self._headers.get(b"content-disposition", b""))
        if disposition != b"form-data" or b"name" not in options:
            raise FormError("A form part has no field name.")
        self._name = options[b"name"].decode("utf-8", errors="replace")
        if b"filename" in options:
            if self._name != self.file_field or self.form.filename is not None:
                raise FormError("The form carries an unexpected file.")
            self.form.filename = options[b"filename"].decode("utf-8", errors="replace")
            self._file = open(self.dest, "xb")  # noqa: SIM115 - closed in part_end or close
            self._writing = True
            self._value = None
        else:
            self._fields += 1
            if self._fields > self.max_fields:
                raise FormError("The form has too many fields.")
            self._writing = False
            self._value = bytearray()

    def part_data(self, data: bytes, start: int, end: int) -> None:
        if self._writing:
            assert self._file is not None
            self.form.file_size += end - start
            if self.form.file_size > self.max_file:
                raise FormError("The upload is too large.", 413)
            self._file.write(data[start:end])
        elif self._value is not None:
            self._value += data[start:end]
            if len(self._value) > self.max_field_bytes:
                raise FormError("A form field is too long.")

    def part_end(self) -> None:
        if self._writing:
            assert self._file is not None
            self._file.close()
            self._file = None
            self._writing = False
        elif self._value is not None:
            text = self._value.decode("utf-8", errors="replace")
            self.form.fields.setdefault(self._name, []).append(text)
            self._value = None

    def end(self) -> None:
        self.complete = True

    def _count_header(self, size: int) -> None:
        self._header_bytes += size
        if self._header_bytes > _MAX_HEADER_BYTES:
            raise FormError("A form part's headers are too long.")
