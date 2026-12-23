import logging

import pytest

from ai_notes.services.retrieval_strategy import RetrievalStrategy, RetrievalStrategyRouter


def test_router_normalizes_filter_paths_without_a_model_call() -> None:
    topic = RetrievalStrategyRouter.from_untrusted_output(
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

    assert topic.strategy is RetrievalStrategy.TOPIC_HYBRID
    assert topic.constraints.as_card_filters()["document_title"] == "Plan"
    assert qa.strategy is RetrievalStrategy.BROAD_DOCUMENT


def test_router_rejects_unknown_or_incomplete_metadata() -> None:
    with pytest.raises(ValueError, match="invalid_retrieval_strategy"):
        RetrievalStrategyRouter.from_untrusted_output(
            {"retrieval_path": "topic_hybrid", "topics": [], "unexpected": "value"}
        )


@pytest.mark.parametrize(
    ("prompt", "expected_strategy", "expected_title"),
    [
        ('What does "Launch Brief" say about approvals?', RetrievalStrategy.TOPIC_HYBRID, "Launch Brief"),
        ("Summarize the whole project plan", RetrievalStrategy.BROAD_DOCUMENT, None),
        ("fetch me problems from neetcode_150", RetrievalStrategy.BROAD_DOCUMENT, "neetcode_150"),
        ("What topics are covered in the plan?", RetrievalStrategy.TOPIC_HYBRID, None),
        ("When is the review scheduled?", RetrievalStrategy.QA_HYBRID, None),
    ],
)
def test_preprocess_answer_query_routes_named_document_broad_topic_and_qa(
    prompt: str, expected_strategy: RetrievalStrategy, expected_title: str | None
) -> None:
    decision = RetrievalStrategyRouter.preprocess_answer_query(prompt)

    assert decision.strategy == expected_strategy
    assert decision.constraints.document_title == expected_title
    assert len(decision.topics) <= 5
    if expected_title == "Launch Brief":
        assert "approvals" in " ".join(decision.topics).casefold()


def test_answer_router_accepts_structured_named_document_and_topics() -> None:
    decision = RetrievalStrategyRouter.from_answer_output(
        {
            "retrieval_path": "topic_hybrid",
            "document_title": "  Launch Brief  ",
            "section_topic": "  Approvals  ",
            "topics": [" approvals ", "owner sign-off"],
        }
    )

    assert decision.strategy == RetrievalStrategy.TOPIC_HYBRID
    assert decision.constraints.document_title == "Launch Brief"
    assert decision.constraints.section_topic == "Approvals"
    assert decision.topics == ("approvals", "owner sign-off")


@pytest.mark.parametrize(
    "payload",
    [
        {"retrieval_path": "unknown", "document_title": None, "section_topic": None, "topics": []},
        {"retrieval_path": "qa_hybrid", "document_title": None, "section_topic": None, "topics": [], "unexpected": True},
        {"retrieval_path": "topic_hybrid", "document_title": None, "section_topic": None, "topics": ["one"] * 6},
    ],
)
def test_answer_router_rejects_malformed_structured_output(payload: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="invalid_answer_retrieval_strategy"):
        RetrievalStrategyRouter.from_answer_output(payload)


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
