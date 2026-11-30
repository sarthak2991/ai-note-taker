import logging

import pytest

from ai_notes.services.retrieval_strategy import RetrievalStrategy, RetrievalStrategyRouter


def test_router_normalizes_existing_filter_paths_without_a_model_call() -> None:
    strict = RetrievalStrategyRouter.from_untrusted_output(
        {
            "document_title": " Plan ",
            "section_topic": " Scope ",
            "has_equation": False,
            "has_table": True,
            "retrieval_path": "topic_hybrid",
            "topics": ["Scope"],
        }
    )
    qa = RetrievalStrategyRouter.from_untrusted_output(
        {
            "document_title": None,
            "section_topic": None,
            "has_equation": False,
            "has_table": False,
            "retrieval_path": "broad_document",
            "topics": [],
        }
    )

    assert strict.strategy is RetrievalStrategy.TOPIC_HYBRID
    assert strict.constraints.as_card_filters()["document_title"] == "Plan"
    assert qa.strategy is RetrievalStrategy.BROAD_DOCUMENT


def test_router_rejects_unknown_or_incomplete_metadata() -> None:
    with pytest.raises(ValueError, match="invalid_retrieval_strategy"):
        RetrievalStrategyRouter.from_untrusted_output(
            {"retrieval_path": "topic_hybrid", "topics": [], "unexpected": "value"}
        )


def test_candidate_log_has_only_scoped_strategy_metadata(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO):
        RetrievalStrategyRouter.log_candidate_count(
            workspace_id="workspace-1",
            actor_email="USER@EXAMPLE.TEST",
            strategy=RetrievalStrategy.QA_HYBRID,
            candidate_count=3,
        )

    assert "workspace_id=workspace-1" in caplog.text
    assert "actor_email=user@example.test" in caplog.text
    assert "candidate_count=3" in caplog.text
