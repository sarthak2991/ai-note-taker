import logging
from pathlib import Path
from threading import Lock
from typing import TextIO
from contextvars import ContextVar

request_id_context: ContextVar[str | None] = ContextVar("request_id", default=None)
_request_capture_context: ContextVar["RequestLogCapture | None"] = ContextVar(
    "request_log_capture", default=None
)


class RequestLogCapture:
    """Request-isolated UTF-8 log file that keeps every formatted record."""

    def __init__(self, path: str | Path, stream: TextIO) -> None:
        self.path = Path(path)
        self.stream = stream
        self._lock = Lock()
        self._closed = False

    def append(self, line: str) -> None:
        with self._lock:
            if self._closed:
                return
            self.stream.write(line + "\n")
            self.stream.flush()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self.stream.close()


def activate_request_capture(capture: RequestLogCapture):
    return _request_capture_context.set(capture)


def reset_request_capture(token) -> None:
    _request_capture_context.reset(token)


class _RequestCaptureHandler(logging.Handler):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_context.get() or "-"
        return True

    def emit(self, record: logging.LogRecord) -> None:
        capture = _request_capture_context.get()
        if capture is not None:
            try:
                capture.append(self.format(record))
            except Exception:
                self.handleError(record)

LOG_FORMAT = (
    "%(asctime)s level=%(levelname)s logger=%(name)s request_id=%(request_id)s "
    "source=%(filename)s:%(lineno)d %(message)s"
)


def configure_logging(level: str) -> None:
    """Configure privacy-safe logging with the emitting source location."""

    logging.basicConfig(
        level=level.upper(),
        format=LOG_FORMAT,
        force=True,
    )
    root = logging.getLogger()
    for existing in root.handlers:
        if not isinstance(existing, _RequestCaptureHandler):
            existing.addFilter(_RequestCaptureHandler())
    if not any(isinstance(handler, _RequestCaptureHandler) for handler in root.handlers):
        handler = _RequestCaptureHandler()
        handler.setFormatter(logging.Formatter(LOG_FORMAT))
        root.addHandler(handler)
