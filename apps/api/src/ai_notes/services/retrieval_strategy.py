"""Typed, model-free selection for existing evidence retrieval paths."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from pydantic import ValidationError

from ai_notes.services.assistant_outputs import RetrievalFilterOutput

logger = logging.getLogger(__name__)


class RetrievalStrategy(StrEnum):
    """The only evidence paths available to application callers."""

    BROAD_DOCUMENT = "broad_document"
    TOPIC_HYBRID = "topic_hybrid"
    STRICT_METADATA = "strict_metadata"
    QA_HYBRID = "qa_hybrid"


@dataclass(frozen=True)
class MetadataConstraints:
    """Validated card metadata filters, independent of assistant route selection."""

    document_title: str | None
    section_topic: str | None
    has_equation: bool
    has_table: bool

    def as_card_filters(self) -> dict[str, str | bool | None]:
        return {
            "document_title": self.document_title,
            "section_topic": self.section_topic,
            "has_equation": self.has_equation,
            "has_table": self.has_table,
        }


@dataclass(frozen=True)
class RetrievalDecision:
    strategy: RetrievalStrategy
    constraints: MetadataConstraints
    topics: tuple[str, ...] = ()


class RetrievalStrategyRouter:
    """Validate output and select a retrieval path without a model call.

    This class intentionally does not rank chunks or check permissions. Its callers
    keep using ``RetrievalService`` and ``CardContextBuilder`` so SQLite/PostgreSQL
    ranking, revision filtering, and authorization boundaries stay in one place.
    """

    @staticmethod
    def from_filter_output(value: RetrievalFilterOutput) -> RetrievalDecision:
        strategy = (
            RetrievalStrategy.BROAD_DOCUMENT
            if value.retrieval_path in {"broad_document", "semantic_cluster"}
            else RetrievalStrategy.TOPIC_HYBRID
        )
        return RetrievalDecision(
            strategy=strategy,
            constraints=MetadataConstraints(
                document_title=value.document_title.strip() if value.document_title else None,
                section_topic=value.section_topic.strip() if value.section_topic else None,
                has_equation=value.has_equation,
                has_table=value.has_table,
            ),
            topics=tuple(topic.strip() for topic in value.topics if topic.strip()),
        )

    @classmethod
    def from_untrusted_output(cls, value: Any) -> RetrievalDecision:
        """Parse the exact existing filter schema and reject unknown fields."""
        try:
            return cls.from_filter_output(RetrievalFilterOutput.model_validate(value))
        except ValidationError as error:
            raise ValueError("invalid_retrieval_strategy") from error

    @staticmethod
    def log_candidate_count(
        *, workspace_id: str, actor_email: str, strategy: RetrievalStrategy, candidate_count: int
    ) -> None:
        """Log routing metadata only; evidence and prompts remain private."""
        logger.info(
            "Retrieval strategy candidates selected workspace_id=%s actor_email=%s "
            "strategy=%s candidate_count=%s",
            workspace_id,
            actor_email.strip().casefold(),
            strategy,
            candidate_count,
        )
