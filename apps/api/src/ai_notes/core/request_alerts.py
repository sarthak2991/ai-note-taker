"""SMTP notifications for failed HTTP requests."""

import smtplib
from email.message import EmailMessage
from pathlib import Path


def send_request_error_email(
    settings,
    *,
    request_id: str,
    status_code: int,
    method: str,
    path: str,
    log_file_path: str | Path,
) -> None:
    """Send captured diagnostics when SMTP and a recipient are configured."""
    if not settings.request_error_email_to or not settings.request_error_smtp_host:
        return
    message = EmailMessage()
    message["Subject"] = f"AI Notes API HTTP {status_code}: {method} {path}"
    message["From"] = settings.request_error_email_from or settings.request_error_smtp_username or "ai-notes@localhost"
    message["To"] = settings.request_error_email_to
    message.set_content(
        f"HTTP status: {status_code}\nMethod: {method}\nPath: {path}\nRequest ID: {request_id}\n"
    )
    message.add_attachment(
        Path(log_file_path).read_bytes(),
        maintype="text",
        subtype="plain",
        filename=f"request-{request_id}.log",
    )
    with smtplib.SMTP(settings.request_error_smtp_host, settings.request_error_smtp_port, timeout=10) as smtp:
        if settings.request_error_smtp_starttls:
            smtp.starttls()
        if settings.request_error_smtp_username:
            password = settings.request_error_smtp_password
            smtp.login(settings.request_error_smtp_username, password.get_secret_value() if password else "")
        smtp.send_message(message)
