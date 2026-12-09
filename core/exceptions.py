"""Exception hierarchy for the Phase 1 pipeline.

Every exception carries a stable machine-readable ``code`` so that reports and
logs can distinguish recoverable provider problems from fatal pipeline errors.
"""

from __future__ import annotations


class PipelineError(Exception):
    """Base class for all pipeline errors."""

    code = "pipeline_error"

    def __init__(self, message: str, *, detail: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.detail = detail

    def as_dict(self) -> dict[str, str | None]:
        return {"code": self.code, "message": self.message, "detail": self.detail}


class ConfigError(PipelineError):
    """Configuration is missing, malformed or internally inconsistent."""

    code = "config_error"


class ProviderError(PipelineError):
    """A media provider failed in a way that is isolated from the run."""

    code = "provider_error"


class ProviderAuthError(ProviderError):
    """Provider rejected our credentials (or credentials are missing)."""

    code = "provider_auth_error"


class ProviderRateLimited(ProviderError):
    """Provider signalled rate limiting (HTTP 429 / 503 with Retry-After)."""

    code = "provider_rate_limited"

    def __init__(self, message: str, *, retry_after_s: float | None = None) -> None:
        super().__init__(message)
        self.retry_after_s = retry_after_s


class ProviderUnavailable(ProviderError):
    """Provider is unreachable or returned a server error."""

    code = "provider_unavailable"


class UnsafeURLError(PipelineError):
    """URL was rejected by the SSRF / scheme / redirect safety policy."""

    code = "unsafe_url"


class DownloadError(PipelineError):
    """Download failed, exceeded a limit, or produced an unusable file."""

    code = "download_error"


class MediaValidationError(PipelineError):
    """Downloaded bytes are not valid, supported or usable media."""

    code = "media_validation_error"


class ModelError(PipelineError):
    """The CLIP ONNX model could not be set up or executed.

    This is deliberately fatal: the pipeline must never silently fall back to
    metadata-only scoring when visual inference is unavailable.
    """

    code = "model_error"


class InsufficientMediaError(PipelineError):
    """Too few candidates passed the mandatory acceptance gates."""

    code = "insufficient_media"
