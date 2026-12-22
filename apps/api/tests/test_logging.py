import logging

from ai_notes.core.logging import LOG_FORMAT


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
