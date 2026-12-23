"""Typed, model-free selection for existing evidence retrieval paths."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from pydantic import ValidationError

from ai_notes.services.assistant_outputs import AnswerRetrievalOutput, RetrievalFilterOutput

logger = logging.getLogger(__name__)


class RetrievalStrategy(StrEnum):
    """The only evidence paths available to application callers."""

    BROAD_DOCUMENT = "broad_document"
    TOPIC_HYBRID = "topic_hybrid"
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
            RetrievalStrategy.TOPIC_HYBRID
            if value.retrieval_path == "topic_hybrid"
            else RetrievalStrategy.BROAD_DOCUMENT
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

    @staticmethod
    def from_answer_output(value: Any) -> RetrievalDecision:
        """Validate the answer-only provider response before using its metadata."""
        try:
            parsed = AnswerRetrievalOutput.model_validate(value)
        except ValidationError as error:
            raise ValueError("invalid_answer_retrieval_strategy") from error
        return RetrievalDecision(
            strategy=RetrievalStrategy(parsed.retrieval_path),
            constraints=MetadataConstraints(
                document_title=parsed.document_title.strip() if parsed.document_title else None,
                section_topic=parsed.section_topic.strip() if parsed.section_topic else None,
                has_equation=False,
                has_table=False,
            ),
            topics=tuple(topic.strip() for topic in parsed.topics if topic.strip()),
        )

    @classmethod
    def from_untrusted_output(cls, value: Any) -> RetrievalDecision:
        """Parse the exact existing filter schema and reject unknown fields."""
        try:
            return cls.from_filter_output(RetrievalFilterOutput.model_validate(value))
        except ValidationError as error:
            raise ValueError("invalid_retrieval_strategy") from error

    @staticmethod
    def preprocess_answer_query(prompt: str) -> RetrievalDecision:
        """Extract lightweight answer intent and select an evidence path.

        This is deliberately independent of source selection: callers still pass
        authorized current workspace revisions to RetrievalService.
        """
        normalized = " ".join(prompt.split())
        title_match = re.search(r"[\"'“]([^\"'”]{2,200})[\"'”]", normalized)
        if title_match is None:
            title_match = re.search(
                r"\b(?:in|from)\s+([\w][\w ._-]{2,100}?\.(?:pdf|docx?|md|txt))\b",
                normalized,
                re.I,
            )
        if title_match is None:
            title_match = re.search(
                r"\b(?:in|from)\s+(?:the\s+)?([\w][\w_-]{2,100})\s*$",
                normalized,
                re.I,
            )
        requested = re.sub(r"[\"'“][^\"'”]+[\"'”]", " ", normalized)
        if title_match is not None:
            requested = requested.replace(title_match.group(1), " ")
        requested = re.sub(
            r"^(?:please\s+)?(?:what|which|who|when|where|why|how)\b(?:\s+does|\s+did|\s+are|\s+is|\s+do)?\s*",
            "", requested, flags=re.I,
        )
        requested = re.sub(
            r"^(?:tell me|explain|summari[sz]e|give me|list|compare)\s+",
            "", requested, flags=re.I,
        )
        requested = re.sub(r"\b(?:in|from|of)\s+(?:the\s+)?(?:document|file|note)\b.*$", "", requested, flags=re.I)
        stop = {"the", "a", "an", "is", "are", "was", "were", "do", "does", "did", "what", "which", "who", "when", "where", "why", "how", "say", "says", "said", "discuss", "discusses", "discussed", "of", "in", "on", "for", "from", "to", "and", "or", "with", "about", "please", "me", "you", "this", "that", "document", "file", "note", "mentioned", "sections", "section", "topics", "topic", "chapters", "chapter", "parts", "part", "aspects", "aspect", "whole", "entire", "fetch", "retrieve", "pull"}
        terms = [word for word in re.findall(r"[\w'-]+", requested) if word.casefold() not in stop]
        topics = tuple(" ".join(terms[index:index + 2]) for index in range(0, len(terms), 2))[:5]
        broad = bool(re.search(
            r"\b(whole|entire|overall|all|complete|summari[sz]e|overview|key points|main points|list|fetch|retrieve|pull)\b",
            normalized, re.I,
        ))
        topic_intent = bool(re.search(
            r"\b(topic|topics|section|sections|chapter|chapters|aspect|aspects|part|parts|about)\b",
            normalized, re.I,
        ))
        strategy = RetrievalStrategy.BROAD_DOCUMENT if broad else (
            RetrievalStrategy.TOPIC_HYBRID if topic_intent else RetrievalStrategy.QA_HYBRID
        )
        return RetrievalDecision(
            strategy=strategy,
            constraints=MetadataConstraints(
                document_title=title_match.group(1).strip() if title_match else None,
                section_topic=None,
                has_equation=bool(re.search(r"\b(equation|formula)\b", normalized, re.I)),
                has_table=bool(re.search(r"\btable\b", normalized, re.I)),
            ),
            topics=topics,
        )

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
