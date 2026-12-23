"""Opt-in, read-only inspection of current database retrieval results."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from ai_notes.core.config import get_settings
from ai_notes.db.models import Attachment, ChunkCard
from ai_notes.services.chunk_cards import CardContextBuilder, CrossEncoderChunkReranker
from ai_notes.services.retrieval import RetrievalService
from ai_notes.services.retrieval_strategy import RetrievalStrategyRouter

logger = logging.getLogger(__name__)
_MAX_LIMIT = 20
_MAX_PROMPT_CHARS = 2_000
_MAX_TEXT_CHARS = 1_200


class _NoModelEncoder:
    """Keep inspection lexical; never load or download a model from this CLI."""

    def encode(self, _text: str) -> list[float]:
        return []


async def _retrieve(
    session: AsyncSession,
    service: RetrievalService,
    *,
    workspace_id: str,
    prompt: str,
    viewer_user_id: str | None,
    limit: int,
    strategy: str,
    attachment_ids: tuple[str, ...],
    query_encoder: Any,
    model_path: str,
    reranker: Any = None,
    post_rrf_cosine_threshold: float | None = None,
    document_title: str | None = None,
    section_topic: str | None = None,
    has_equation: bool = False,
    has_table: bool = False,
    metadata_topics: tuple[str, ...] = (),
) -> list[Any]:
    if strategy == "qa_hybrid" or not attachment_ids:
        retrieval_kwargs: dict[str, Any] = {
            "workspace_id": workspace_id,
            "prompt": prompt,
            "viewer_user_id": viewer_user_id,
            "limit": limit,
            "rerank": reranker is not None,
        }
        if strategy == "broad_document" and (
            document_title or section_topic or has_equation or has_table or metadata_topics
        ):
            retrieval_kwargs.update(
                document_title=document_title,
                section_topic=section_topic,
                has_equation=has_equation,
                has_table=has_table,
                metadata_topics=metadata_topics,
            )
        if post_rrf_cosine_threshold is not None:
            retrieval_kwargs["post_rrf_cosine_threshold"] = post_rrf_cosine_threshold
        rows = await service.retrieve_workspace(session, **retrieval_kwargs)
        return [dict(chunk_id=row.chunk_id, source_id=row.note_id or row.attachment_id,
                     source_type=row.source_type, name=row.name,
                     revision_id=row.revision_id, section_path=row.section_path,
                     card_section_topic=row.card_section_topic, card_topics=row.card_topics,
                     score=row.score, text=row.text) for row in rows]
    attachments = list((await session.execute(select(Attachment).where(
        Attachment.id.in_(attachment_ids), Attachment.workspace_id == workspace_id,
        Attachment.deleted_at.is_(None), Attachment.drive_trashed.is_(False),
    ))).scalars())
    if viewer_user_id is not None:
        attachments = [item for item in attachments if item.knowledge_scope != "personal"
                       or item.created_by_user_id == viewer_user_id]
    revisions = {item.id: item.drive_revision_id for item in attachments if item.drive_revision_id}
    if set(revisions) != set(attachment_ids):
        raise ValueError("selected_attachment_unavailable_or_out_of_scope")
    card_rows = await session.execute(select(ChunkCard.model_name, ChunkCard.model_revision)
        .where(ChunkCard.workspace_id == workspace_id).distinct())
    card_models = list(card_rows)
    if not card_models:
        return []
    builder = CardContextBuilder(
        provider_name=tuple({item[0] for item in card_models}),
        model=tuple({item[1] for item in card_models}),
    )
    if strategy == "broad_document":
        context = await builder.build_broad_document_context(
            session, workspace_id=workspace_id, attachment_revisions=revisions,
            instruction=prompt, query_vector=(), topics=[prompt],
        )
    elif strategy == "topic_hybrid":
        if not Path(model_path).exists():
            raise ValueError("topic_hybrid_requires_existing_local_embedding_model")
        query_vector = tuple(query_encoder.encode(prompt))
        context = await builder.build_topic_hybrid_context(
            session, workspace_id=workspace_id, attachment_revisions=revisions,
            instruction=prompt, topics=[prompt], query_vector=query_vector,
        )
    else:
        raise ValueError("invalid_retrieval_strategy")
    return [] if context is None else [
        dict(chunk_id=chunk.id, source_id=attachment_id, source_type=source_type,
             name=next(item.drive_name or item.drive_file_id for item in attachments if item.id == attachment_id),
             revision_id=revision_id, section_path=chunk.section_path or (),
             score=None, text=chunk.search_text)
        for chunk, _note_id, attachment_id, source_type, revision_id, _description
        in context.chunks
        if attachment_id in revisions and revisions[attachment_id] == revision_id
    ]


async def inspect_db_retrieval(
    *,
    database_url: str,
    workspace_id: str,
    prompt: str,
    viewer_user_id: str | None,
    all_workspace_operator: bool,
    limit: int = 8,
    strategy: str = "qa_hybrid",
    attachment_ids: tuple[str, ...] = (),
    post_rrf_cosine_threshold: float | None = None,
    auto_route: bool = False,
) -> dict[str, object]:
    """Return bounded evidence from one explicitly scoped read-only query."""
    if not database_url or not database_url.strip():
        raise ValueError("database_url_required")
    if not workspace_id or not workspace_id.strip():
        raise ValueError("workspace_required")
    if not prompt or not prompt.strip() or len(prompt) > _MAX_PROMPT_CHARS:
        raise ValueError("prompt_required_or_too_long")
    if not all_workspace_operator and not viewer_user_id:
        raise ValueError("viewer_user_id_or_operator_mode_required")
    if all_workspace_operator and viewer_user_id:
        raise ValueError("choose_viewer_or_operator_mode")
    if isinstance(limit, bool) or not 1 <= limit <= _MAX_LIMIT:
        raise ValueError("limit_out_of_range")
    if post_rrf_cosine_threshold is not None and not -1 <= post_rrf_cosine_threshold <= 1:
        raise ValueError("post_rrf_cosine_threshold_out_of_range")
    if strategy not in {"qa_hybrid", "broad_document", "topic_hybrid"}:
        raise ValueError("invalid_retrieval_strategy")
    decision = RetrievalStrategyRouter.preprocess_answer_query(prompt) if auto_route else None
    effective_strategy = decision.strategy.value if decision is not None else strategy
    metadata_decision = decision or (
        RetrievalStrategyRouter.preprocess_answer_query(prompt)
        if effective_strategy == "broad_document" and not attachment_ids else None
    )
    if auto_route and attachment_ids:
        raise ValueError("auto_route_does_not_accept_attachment_ids")

    settings = get_settings()
    encoder: Any = _NoModelEncoder()
    model_available = Path(settings.content_embedding_model_path).exists()
    if model_available:
        from ai_kit.embeddings import SentenceTransformerEmbeddingEncoder

        encoder = SentenceTransformerEmbeddingEncoder(settings.content_embedding_model_path)
    reranker: Any = None
    reranker_path = Path(settings.create_cross_encoder_model_path)
    if reranker_path.exists():
        reranker = CrossEncoderChunkReranker(str(reranker_path))
    service = RetrievalService(
        encoder=encoder,
        model_name=settings.content_embedding_model_name,
        model_revision=settings.content_embedding_model_revision,
        reranker=reranker,
    )
    engine = None
    try:
        engine = create_async_engine(database_url, pool_pre_ping=True)
        async with engine.connect() as connection:
            async with connection.begin():
                if connection.dialect.name == "postgresql":
                    await connection.exec_driver_sql("SET TRANSACTION READ ONLY")
                elif connection.dialect.name == "sqlite":
                    await connection.exec_driver_sql("PRAGMA query_only = ON")
                else:
                    raise ValueError("unsupported_readonly_database_dialect")
                session = AsyncSession(bind=connection, expire_on_commit=False)
                try:
                    retrieve_kwargs: dict[str, Any] = {
                        "session": session,
                        "service": service,
                        "workspace_id": workspace_id,
                        "prompt": prompt,
                        "viewer_user_id": viewer_user_id,
                        "limit": min(limit * 4, 80) if not attachment_ids and (
                            effective_strategy in {"broad_document", "topic_hybrid"}
                            or (decision is not None and decision.constraints.document_title)
                        ) else limit,
                        "strategy": effective_strategy,
                        "attachment_ids": () if auto_route else attachment_ids,
                        "query_encoder": encoder,
                        "model_path": settings.content_embedding_model_path,
                    }
                    if metadata_decision is not None:
                        retrieve_kwargs.update(
                            document_title=metadata_decision.constraints.document_title,
                            section_topic=metadata_decision.constraints.section_topic,
                            has_equation=metadata_decision.constraints.has_equation,
                            has_table=metadata_decision.constraints.has_table,
                            metadata_topics=metadata_decision.topics,
                        )
                    use_qa_options = effective_strategy == "qa_hybrid"
                    if reranker is not None and use_qa_options:
                        retrieve_kwargs["reranker"] = reranker
                    qa_threshold = post_rrf_cosine_threshold
                    if decision is not None and decision.strategy.value == "qa_hybrid" and qa_threshold is None:
                        qa_threshold = settings.qa_post_rrf_cosine_threshold
                    if qa_threshold is not None and use_qa_options:
                        retrieve_kwargs["post_rrf_cosine_threshold"] = qa_threshold
                    rows = await _retrieve(
                        **retrieve_kwargs,
                    )
                finally:
                    await session.close()
                await connection.rollback()
    except ValueError:
        raise
    except Exception:
        logger.warning("DB retrieval inspection failed scope=system operation=inspect-db-retrieval")
        raise RuntimeError("database_retrieval_inspection_failed") from None
    finally:
        if engine is not None:
            await engine.dispose()

    if decision is not None and not attachment_ids:
        title = (decision.constraints.document_title or "").casefold()
        topics = (
            tuple(topic.casefold() for topic in decision.topics)
            if decision.strategy.value == "topic_hybrid" else ()
        )
        def route_rank(row: dict[str, Any]) -> tuple[int, int, float]:
            name_match = int(bool(title) and title in str(row.get("name", "")).casefold())
            metadata = (*row.get("section_path", ()), row.get("card_section_topic", ""), *row.get("card_topics", ()))
            topic_matches = sum(
                1 for value in metadata
                if any(topic in str(value).casefold() for topic in topics)
            )
            score = float(row["score"]) if row.get("score") is not None else 0.0
            return name_match, topic_matches, score
        rows = sorted(rows, key=route_rank, reverse=True)

    results = [
        {
            "chunk_id": row["chunk_id"],
            "source_id": row.get("source_id"),
            "source_type": row["source_type"],
            "name": row["name"][:240],
            "revision_id": row["revision_id"][:240],
            "section_path": list(row["section_path"][:12]),
            "score": round(float(row["score"]), 6) if row["score"] is not None else None,
            "text": row["text"][:_MAX_TEXT_CHARS],
        }
        for row in rows[:limit]
    ]
    return {
        "strategy": decision.strategy.value if decision is not None else effective_strategy,
        "auto_route": auto_route,
        "route": ({
            "strategy": decision.strategy.value,
            "topics": list(decision.topics),
            "document_title": decision.constraints.document_title,
            "router": "deterministic_preprocess_fallback",
        } if decision is not None else None),
        "retrieval_mode": "stored_vector_and_lexical" if model_available else "lexical_only_model_not_present",
        "freshness": "database_current_revision_only_drive_not_rechecked",
        "reranking": "cross_encoder_loaded" if reranker is not None else "cross_encoder_not_present",
        "post_rrf_cosine_threshold": post_rrf_cosine_threshold,
        "result_count": len(results),
        "results": results,
    }
