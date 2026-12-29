"""Load the shared proposal Markdown renderer for inline review pages."""

from functools import lru_cache
from importlib.resources import files


@lru_cache(maxsize=1)
def proposal_markdown_core() -> str:
    """Return the dependency-free parser shared with the mobile web renderer."""
    return files("ai_notes").joinpath("static", "proposal-markdown-core.js").read_text(encoding="utf-8")


@lru_cache(maxsize=1)
def proposal_presentation_core() -> str:
    """Return shared proposal section comparison and summary helpers."""
    return files("ai_notes").joinpath("static", "proposal-presentation-core.js").read_text(encoding="utf-8")
