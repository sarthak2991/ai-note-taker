import logging
from io import StringIO
from pathlib import Path

from ai_notes.core.logging import (
    LOG_FORMAT,
    RequestLogCapture,
    _RequestCaptureHandler,
    activate_request_capture,
    reset_request_capture,
)


def _request_log_record(message: str) -> logging.LogRecord:
    return logging.LogRecord(
        name="ai_notes.api.test",
        level=logging.INFO,
        pathname="/srv/ai_notes/api/test.py",
        lineno=12,
        msg=message,
        args=(),
        exc_info=None,
    )


def test_request_capture_handler_records_message_while_capture_is_open() -> None:
    stream = StringIO()
    capture = RequestLogCapture(Path("request.log"), stream)
    handler = _RequestCaptureHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    token = activate_request_capture(capture)

    try:
        handler.handle(_request_log_record("active capture message"))
        assert stream.getvalue() == "active capture message\n"
    finally:
        reset_request_capture(token)
        capture.close()


def test_request_capture_handler_ignores_record_after_capture_is_closed(
    capsys, monkeypatch
) -> None:
    stream = StringIO()
    capture = RequestLogCapture(Path("request.log"), stream)
    capture.close()
    assert stream.closed
    handler = _RequestCaptureHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    handle_error_calls: list[logging.LogRecord] = []
    monkeypatch.setattr(handler, "handleError", handle_error_calls.append)
    token = activate_request_capture(capture)
    monkeypatch.setattr(logging, "raiseExceptions", True)

    try:
        handler.handle(_request_log_record("late capture message"))
    finally:
        reset_request_capture(token)

    captured = capsys.readouterr()
    assert handle_error_calls == []
    assert captured.out == ""
    assert "Logging error" not in captured.err
    assert "I/O operation on closed file" not in captured.err


def test_log_format_includes_emitting_source_and_line_number() -> None:
    formatter = logging.Formatter(LOG_FORMAT)
    record = logging.makeLogRecord(
        {
            "name": "ai_notes.api.errors",
            "levelno": logging.ERROR,
            "levelname": "ERROR",
            "pathname": "/srv/ai_notes/api/errors.py",
            "filename": "errors.py",
            "lineno": 82,
            "request_id": "request-123",
            "msg": "Unhandled request failed scope=system request_id=request-123",
            "args": (),
        }
    )

    rendered = formatter.format(record)

    assert "source=errors.py:82" in rendered


def test_request_alert_log_format_preserves_emitting_source() -> None:
    formatter = logging.Formatter(LOG_FORMAT)
    record = logging.makeLogRecord(
        {
            "name": "ai_notes.core.request_alerts",
            "levelno": logging.INFO,
            "levelname": "INFO",
            "pathname": "/srv/ai_notes/core/request_alerts.py",
            "filename": "request_alerts.py",
            "lineno": 27,
            "request_id": "request-mail-123",
            "msg": "Request alert prepared scope=system request_id=request-mail-123",
            "args": (),
        }
    )

    rendered = formatter.format(record)

    assert "source=request_alerts.py:27" in rendered
    assert "request_id=request-mail-123" in rendered
