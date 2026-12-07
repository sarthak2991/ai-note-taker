"""Fail-closed model selection checks for delegated workflow roles."""

from __future__ import annotations


class ModelSelectionError(RuntimeError):
    """Raised when a required delegated model cannot be used exactly."""


def require_exact_model(
    *, requested_model: str, available_models: set[str], selected_model: str | None = None
) -> str:
    """Return the requested model or reject unavailable/substituted selection."""

    if requested_model not in available_models:
        raise ModelSelectionError(
            f"Required model unavailable: requested={requested_model}"
        )
    if selected_model is not None and selected_model != requested_model:
        raise ModelSelectionError(
            "Model substitution denied: "
            f"requested={requested_model} selected={selected_model}"
        )
    return requested_model
