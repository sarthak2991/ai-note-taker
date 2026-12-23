import asyncio
import logging
from pathlib import Path
import tempfile
from email.message import EmailMessage

import pytest

from ai_notes.core.config import Settings
from ai_notes.core import logging as app_logging
from ai_notes.core import request_alerts


@pytest.mark.anyio
async def test_request_log_capture_isolated_between_concurrent_tasks() -> None:
    capture_handler = app_logging._RequestCaptureHandler()
    capture_handler.setFormatter(logging.Formatter("%(message)s"))
    root = logging.getLogger()
    root.addHandler(capture_handler)
    logger = logging.getLogger("request-capture-test")

    async def emit(line: str) -> list[str]:
        file = tempfile.NamedTemporaryFile(mode="w+", encoding="utf-8", delete=False)
        capture = app_logging.RequestLogCapture(file.name, file)
        token = app_logging.activate_request_capture(capture)
        try:
            await asyncio.sleep(0)
            logger.warning(line)
            capture.close()
            return [Path(file.name).read_text()]
        finally:
            app_logging.reset_request_capture(token)
            Path(file.name).unlink(missing_ok=True)

    try:
        left, right = await asyncio.gather(emit("left request"), emit("right request"))
    finally:
        root.removeHandler(capture_handler)

    assert any("left request" in line for line in left)
    assert all("right request" not in line for line in left)
    assert any("right request" in line for line in right)
    assert all("left request" not in line for line in right)


@pytest.mark.anyio
async def test_http_request_ids_are_fresh_and_failures_email_captured_logs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from httpx import ASGITransport, AsyncClient

    from ai_notes import main

    alerts: list[dict[str, object]] = []

    def capture_alert(settings, **kwargs) -> None:
        kwargs["captured_file_text"] = Path(kwargs["log_file_path"]).read_text()
        kwargs["captured_file_path"] = Path(kwargs["log_file_path"])
        alerts.append(kwargs)

    monkeypatch.setattr(main, "send_request_error_email", capture_alert)
    app_logging.configure_logging("INFO")
    isolated_app = main.create_app()
    logger = logging.getLogger("request-alert-http-test")

    @isolated_app.get("/test-failure")
    async def fail() -> None:
        logger.error("diagnostic traceback marker")
        from fastapi import HTTPException

        raise HTTPException(status_code=409, detail="conflict")

    @isolated_app.get("/test-success")
    async def succeed() -> dict[str, str]:
        logger.info("success marker")
        return {"ok": "yes"}

    transport = ASGITransport(app=isolated_app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        first = await client.get("/test-failure", headers={"x-request-id": "caller-id"})
        second = await client.get("/test-failure", headers={"x-request-id": "caller-id"})
        success = await client.get("/test-success")

    assert first.status_code == 409
    assert second.status_code == 409
    assert first.headers["x-request-id"] != "caller-id"
    assert first.headers["x-request-id"] != second.headers["x-request-id"]
    assert first.headers["x-request-id"] == alerts[0]["request_id"]
    assert second.headers["x-request-id"] == alerts[1]["request_id"]
    assert alerts[0]["status_code"] == 409
    assert "diagnostic traceback marker" in alerts[0]["captured_file_text"]
    assert alerts[0]["request_id"] in alerts[0]["captured_file_text"]
    assert "Request handling started scope=system" in alerts[0]["captured_file_text"]
    assert "Request response prepared scope=system" in alerts[0]["captured_file_text"]
    assert "Request response body sent scope=system" in alerts[0]["captured_file_text"]
    assert alerts[0]["captured_file_text"].index("Request handling started") < alerts[0]["captured_file_text"].index(
        "Request response prepared"
    )
    assert "method=GET path=/test-failure status=409" in alerts[0]["captured_file_text"]
    assert "source=main.py:" in alerts[0]["captured_file_text"]
    assert "exception_origin=test_request_alerts.py:" in alerts[0]["captured_file_text"]
    assert not alerts[0]["captured_file_path"].exists()
    assert not alerts[1]["captured_file_path"].exists()
    assert success.status_code == 200
    assert len(alerts) == 2


@pytest.mark.anyio
async def test_only_configured_http_statuses_trigger_email_alerts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi.responses import Response
    from httpx import ASGITransport, AsyncClient

    from ai_notes import main

    alerts: list[int] = []

    def capture_alert(settings, **kwargs) -> None:
        alerts.append(kwargs["status_code"])

    monkeypatch.setattr(main, "send_request_error_email", capture_alert)
    isolated_app = main.create_app()

    @isolated_app.get("/status/{status_code}")
    async def status_response(status_code: int) -> Response:
        return Response(status_code=status_code)

    statuses = (400, 401, 403, 404, 405, 409, 413, 422, 429, 500, 502, 503)
    expected_alert_statuses = {409, 413, 500, 502, 503}
    transport = ASGITransport(app=isolated_app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        responses = [await client.get(f"/status/{status_code}") for status_code in statuses]

    assert [response.status_code for response in responses] == list(statuses)
    expected_alerts = [status_code for status_code in statuses if status_code in expected_alert_statuses]
    assert alerts == expected_alerts


@pytest.mark.anyio
async def test_http_500_email_transport_failure_does_not_change_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from httpx import ASGITransport, AsyncClient

    from ai_notes import main

    mail_log_paths: list[Path] = []

    def fail_mail(settings, **kwargs) -> None:
        mail_log_paths.append(Path(kwargs["log_file_path"]))
        raise OSError("mail transport unavailable")

    monkeypatch.setattr(main, "send_request_error_email", fail_mail)
    isolated_app = main.create_app()

    @isolated_app.get("/test-unhandled-alert")
    async def fail() -> None:
        raise RuntimeError("private traceback diagnostic")

    transport = ASGITransport(app=isolated_app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/test-unhandled-alert")

    assert response.status_code == 500
    assert response.headers["x-request-id"] == response.json()["request_id"]
    assert "private traceback diagnostic" not in response.text
    assert len(mail_log_paths) == 1
    assert not mail_log_paths[0].exists()


@pytest.mark.anyio
async def test_streamed_error_alert_includes_last_body_log(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi.responses import StreamingResponse
    from httpx import ASGITransport, AsyncClient
    from ai_notes import main

    attachments: list[str] = []

    def capture_alert(settings, **kwargs) -> str:
        attachments.append(Path(kwargs["log_file_path"]).read_text())
        return "sent"

    monkeypatch.setattr(main, "send_request_error_email", capture_alert)
    app_logging.configure_logging("INFO")
    isolated_app = main.create_app()
    stream_logger = logging.getLogger("request-alert-stream-test")

    @isolated_app.get("/test-stream-error")
    async def stream_error() -> StreamingResponse:
        async def chunks():
            yield b"first"
            stream_logger.warning("Final stream chunk emitted scope=system request_id=stream-test")
            yield b"last"

        return StreamingResponse(chunks(), status_code=503)

    async with AsyncClient(transport=ASGITransport(app=isolated_app), base_url="http://test") as client:
        response = await client.get("/test-stream-error")

    assert response.status_code == 503
    assert response.content == b"firstlast"
    assert len(attachments) == 1
    assert "Final stream chunk emitted" in attachments[0]
    assert attachments[0].index("Final stream chunk emitted") < attachments[0].index("Request response body sent")


@pytest.mark.anyio
async def test_large_concurrent_requests_get_complete_isolated_attachments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from httpx import ASGITransport, AsyncClient

    from ai_notes import main

    alerts: list[dict[str, object]] = []

    def capture_alert(settings, **kwargs) -> None:
        path = Path(kwargs["log_file_path"])
        alerts.append({**kwargs, "text": path.read_text(), "path": path})

    monkeypatch.setattr(main, "send_request_error_email", capture_alert)
    app_logging.configure_logging("INFO")
    isolated_app = main.create_app()
    logger = logging.getLogger("request-alert-concurrency-test")

    @isolated_app.get("/large-failure/{marker}")
    async def large_failure(marker: str) -> None:
        for index in range(130):
            logger.error("%s record=%03d %s", marker, index, "x" * 500)
            if index == 60:
                await asyncio.sleep(0)
        from fastapi import HTTPException

        raise HTTPException(status_code=503, detail="unavailable")

    transport = ASGITransport(app=isolated_app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        responses = await asyncio.gather(
            client.get("/large-failure/alpha"),
            client.get("/large-failure/bravo"),
        )

    assert [response.status_code for response in responses] == [503, 503]
    assert len(alerts) == 2
    for marker, alert in zip(("alpha", "bravo"), alerts, strict=True):
        content = alert["text"]
        assert content.count(f"{marker} record=") == 130
        assert "x" * 500 in content
        assert "alpha record=" not in content if marker == "bravo" else "bravo record=" not in content
        assert alert["request_id"] in content
        assert not alert["path"].exists()


def test_request_error_email_includes_traceback_and_request_correlation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: list[EmailMessage] = []

    class FakeSMTP:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            pass

        def starttls(self) -> None:
            pass

        def send_message(self, message: EmailMessage) -> None:
            sent.append(message)

    monkeypatch.setattr(request_alerts.smtplib, "SMTP", FakeSMTP)
    settings = Settings(
        _env_file=None,
        request_error_email_to="ops@example.com",
        request_error_email_from="api@example.com",
        request_error_smtp_host="smtp.example.com",
    )

    outcome = request_alerts.send_request_error_email(
        settings,
        request_id="request-abc",
        status_code=500,
        method="POST",
        path="/api/test",
        log_file_path=_make_log_file("Traceback (most recent call last):\nRuntimeError: failed\n"),
    )

    assert len(sent) == 1
    assert outcome == "sent"
    assert sent[0]["To"] == "ops@example.com"
    body = sent[0].get_body().get_content()
    assert "request-abc" in body
    assert "Traceback" not in body
    attachment = next(part for part in sent[0].iter_attachments())
    attachment_text = attachment.get_content()
    assert "Traceback (most recent call last):" in attachment_text
    assert "RuntimeError: failed" in attachment_text


def test_request_alert_prepared_log_has_request_and_emitting_source(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    class FakeSMTP:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            pass

        def starttls(self) -> None:
            pass

        def send_message(self, message: EmailMessage) -> None:
            pass

    monkeypatch.setattr(request_alerts.smtplib, "SMTP", FakeSMTP)
    settings = Settings(
        _env_file=None,
        request_error_email_to="ops@example.com",
        request_error_smtp_host="smtp.example.com",
    )
    log_file = _make_log_file("captured request log")
    original_read_bytes = Path.read_bytes
    read_saw_prepared: list[bool] = []

    def observe_attachment_read(path: Path) -> bytes:
        read_saw_prepared.append(any("Request alert prepared" in r.getMessage() for r in caplog.records))
        return original_read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", observe_attachment_read)

    with caplog.at_level(logging.INFO, logger="ai_notes.core.request_alerts"):
        result = request_alerts.send_request_error_email(
            settings,
            request_id="request-timeline",
            status_code=503,
            method="GET",
            path="/api/failure",
            log_file_path=log_file,
        )

    assert result == "sent"
    record = next(r for r in caplog.records if "Request alert prepared" in r.getMessage())
    assert "request_id=request-timeline" in record.getMessage()
    assert record.pathname.endswith("request_alerts.py")
    assert record.lineno > 0
    assert read_saw_prepared == [True]


def test_request_error_email_reports_skipped_when_unconfigured(tmp_path: Path) -> None:
    outcome = request_alerts.send_request_error_email(
        Settings(_env_file=None, request_error_email_to=None, request_error_smtp_host=None),
        request_id="request-abc", status_code=500, method="GET", path="/api/test",
        log_file_path=tmp_path / "unused.log",
    )
    assert outcome == "skipped"


def test_email_transport_failure_is_propagated_to_middleware_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class BrokenSMTP:
        def __init__(self, *args, **kwargs) -> None:
            raise OSError("mail transport unavailable")

    monkeypatch.setattr(request_alerts.smtplib, "SMTP", BrokenSMTP)
    settings = Settings(
        _env_file=None,
        request_error_email_to="ops@example.com",
        request_error_smtp_host="smtp.example.com",
    )

    log_file = _make_log_file("")
    with pytest.raises(OSError, match="mail transport unavailable"):
        request_alerts.send_request_error_email(
            settings,
            request_id="request-abc",
            status_code=500,
            method="GET",
            path="/api/test",
            log_file_path=log_file,
        )
    assert log_file.exists()


def _make_log_file(content: str) -> Path:
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False) as file:
        file.write(content)
        return Path(file.name)
