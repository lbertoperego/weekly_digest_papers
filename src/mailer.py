from __future__ import annotations

import logging
import os
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

import requests

logger = logging.getLogger(__name__)

RESEND_API_URL = "https://api.resend.com/emails"


def _parse_recipients(raw: str) -> list[str]:
    return [addr.strip() for addr in raw.split(",") if addr.strip()]


def send_via_gmail(
    sender: str,
    recipients: list[str],
    subject: str,
    plain_text: str,
    html_body: str,
    app_password: str,
) -> None:
    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = ", ".join(recipients)
    msg.attach(MIMEText(plain_text, "plain", "utf-8"))
    msg.attach(MIMEText(html_body, "html", "utf-8"))

    with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=30) as server:
        server.login(sender, app_password)
        server.sendmail(sender, recipients, msg.as_string())
    logger.info("Sent email via Gmail SMTP to %s", ", ".join(recipients))


def send_via_resend(
    sender: str,
    recipients: list[str],
    subject: str,
    plain_text: str,
    html_body: str,
    api_key: str,
) -> None:
    resp = requests.post(
        RESEND_API_URL,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "from": sender,
            "to": recipients,
            "subject": subject,
            "text": plain_text,
            "html": html_body,
        },
        timeout=30,
    )
    resp.raise_for_status()
    logger.info("Sent email via Resend API to %s", ", ".join(recipients))


def send_digest_email(
    provider: str,
    subject: str,
    plain_text: str,
    html_body: str,
) -> None:
    provider_clean = provider.strip().lower()
    sender = os.getenv("EMAIL_FROM", "").strip()
    recipients = _parse_recipients(os.getenv("EMAIL_TO", ""))

    if not sender or not recipients:
        raise ValueError(
            "EMAIL_FROM and EMAIL_TO environment variables must be set to send email."
        )

    if provider_clean == "gmail":
        # Google displays App Passwords in 4-character groups separated by spaces; strip spaces safely.
        app_password = "".join(os.getenv("GMAIL_APP_PASSWORD", "").split())
        if not app_password:
            raise ValueError(
                "GMAIL_APP_PASSWORD environment variable is required when email.provider is 'gmail'."
            )
        send_via_gmail(sender, recipients, subject, plain_text, html_body, app_password)
    elif provider_clean == "resend":
        api_key = os.getenv("RESEND_API_KEY", "").strip()
        if not api_key:
            raise ValueError(
                "RESEND_API_KEY environment variable is required when email.provider is 'resend'."
            )
        send_via_resend(sender, recipients, subject, plain_text, html_body, api_key)
    else:
        raise ValueError(f"Unsupported email provider '{provider}'. Use 'gmail' or 'resend'.")
