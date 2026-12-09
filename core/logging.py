"""Logging setup with secret redaction.

Reports and logs must never contain API keys, so every log record passes through
a filter that masks any known credential value.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path

_CONFIGURED = False
_SECRETS: set[str] = set()
_REDACTED = "[REDACTED]"

_KEY_PATTERN = re.compile(
    r"(?i)(api[_-]?key|token|secret|authorization)([\"'=:\s]+)([A-Za-z0-9\-_\.]{6,})"
)
_BEARER_PATTERN = re.compile(r"(?i)(bearer\s+)([A-Za-z0-9\-_\.]{6,})")


def register_secret(value: str | None) -> None:
    if value and len(value) >= 4:
        _SECRETS.add(value)


def register_secrets_from_env(names: list[str]) -> None:
    for name in names:
        register_secret(os.environ.get(name))


def redact(text: str) -> str:
    """Remove known secrets and common credential patterns from a string."""
    for secret in _SECRETS:
        if secret in text:
            text = text.replace(secret, _REDACTED)
    text = _KEY_PATTERN.sub(lambda m: f"{m.group(1)}{m.group(2)}{_REDACTED}", text)
    text = _BEARER_PATTERN.sub(lambda m: f"{m.group(1)}{_REDACTED}", text)
    return text


class RedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if _SECRETS:
            try:
                message = record.getMessage()
            except Exception:  # pragma: no cover - defensive
                return True
            redacted = redact(message)
            if redacted != message:
                record.msg = redacted
                record.args = ()
        return True


def configure_logging(
    level: str = "INFO",
    log_file: Path | None = None,
    *,
    secrets: list[str] | None = None,
    force: bool = False,
) -> None:
    """Configure root logging once per process."""
    global _CONFIGURED
    for secret in secrets or []:
        register_secret(secret)

    if _CONFIGURED and not force:
        return

    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(
        fmt="%(asctime)s %(levelname)-7s %(name)-28s %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    redactor = RedactingFilter()

    console = logging.StreamHandler()
    console.setFormatter(formatter)
    console.addFilter(redactor)
    root.addHandler(console)

    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        file_handler.addFilter(redactor)
        root.addHandler(file_handler)

    # These libraries are extremely chatty at INFO and add no value here.
    for noisy in ("httpx", "httpcore", "urllib3", "PIL", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
