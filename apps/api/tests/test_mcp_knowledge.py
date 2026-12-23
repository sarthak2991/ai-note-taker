import pytest

from ai_notes.db.models import User, Workspace
from ai_notes.services.assistant import AssistantReply, Citation
from ai_notes.services.mcp_knowledge import McpKnowledgeService
from ai_notes.services.retrieval_strategy import RetrievalStrategy, RetrievalStrategyRouter


class FakeAssistant:
    def __init__(self, reply: AssistantReply) -> None:
        self.reply = reply
        self.calls: list[dict[str, object]] = []

    async def submit(self, *_: object, **kwargs: object) -> AssistantReply:
        self.calls.append(kwargs)
        return self.reply


def _reply(*, answer: str | None, citations: tuple[Citation, ...]) -> AssistantReply:
    return AssistantReply(
        "conversation", "run", "answer_from_notes", "answer", answer, citations, None, None
    )


@pytest.mark.anyio
async def test_knowledge_service_uses_notes_only_and_returns_origin_marker() -> None:
    assistant = FakeAssistant(
        _reply(
            answer="Authentication is required.",
            citations=(Citation("chunk-1", "note-1", None, "note", "drive", "Plan", "rev-1"),),
        )
    )
    service = McpKnowledgeService(assistant=assistant)  # type: ignore[arg-type]
    user = User(id="user", google_subject="subject", email="owner@example.test")
    workspace = Workspace(id="workspace", name="Workspace")

    result = await service.answer(
        None,
        user=user,
        workspace=workspace,
        question="What was decided?",
        note_ids=["note-1"],  # type: ignore[arg-type]
    )

    assert result.status == "answered"
    assert result.origin == "ai_notes.ask_knowledge"
    assert assistant.calls[0]["explicit_route"] == "answer_from_notes"
    assert assistant.calls[0]["response_mode"] == "notes"
    assert assistant.calls[0]["retrieval_strategy"] is None
    assert result.retrieval_strategy == RetrievalStrategy.QA_HYBRID
    assert assistant.calls[0]["defer_conversation_persistence"] is True


@pytest.mark.anyio
async def test_knowledge_answer_routes_without_selected_attachment_ids() -> None:
    assistant = FakeAssistant(
        _reply(
            answer="The note says authentication is required.",
            citations=(Citation("chunk-1", "note-1", None, "note", "drive", "Plan", "rev-1"),),
        )
    )
    service = McpKnowledgeService(assistant=assistant)  # type: ignore[arg-type]

    await service.answer(
        None,
        user=User(id="user", google_subject="subject", email="owner@example.test"),
        workspace=Workspace(id="workspace", name="Workspace"),
        question="What is required?",
        note_ids=["note-1"],
    )

    call = assistant.calls[0]
    assert call["explicit_route"] == "answer_from_notes"
    assert call["note_ids"] == ["note-1"]
    assert call.get("attachment_ids") in (None, [])


@pytest.mark.anyio
async def test_knowledge_answer_leaves_exact_named_broad_prompt_for_shared_preprocessing() -> None:
    assistant = FakeAssistant(
        AssistantReply(
            "conversation", "run", "answer_from_notes", "answer", "Found problems.",
            (Citation("chunk-1", "note-1", None, "note", "drive", "neetcode_150", "rev-1"),),
            None, None, retrieval_strategy=RetrievalStrategy.BROAD_DOCUMENT,
        )
    )
    service = McpKnowledgeService(assistant=assistant)  # type: ignore[arg-type]
    prompt = "fetch me problems from neetcode_150"

    result = await service.answer(
        None,
        user=User(id="user", google_subject="subject", email="owner@example.test"),
        workspace=Workspace(id="workspace", name="Workspace"),
        question=prompt,
        note_ids=[],
    )

    call = assistant.calls[0]
    assert call["prompt"] == prompt
    assert call["retrieval_strategy"] is None
    assert call.get("attachment_ids") in (None, [])
    assert result.retrieval_strategy == RetrievalStrategy.BROAD_DOCUMENT


@pytest.mark.anyio
@pytest.mark.parametrize("strategy", [RetrievalStrategy.QA_HYBRID, RetrievalStrategy.TOPIC_HYBRID])
async def test_knowledge_service_forwards_requested_retrieval_strategy(
    strategy: RetrievalStrategy,
) -> None:
    assistant = FakeAssistant(
        _reply(
            answer="Authentication is required.",
            citations=(Citation("chunk-1", "note-1", None, "note", "drive", "Plan", "rev-1"),),
        )
    )
    service = McpKnowledgeService(assistant=assistant)  # type: ignore[arg-type]
    user = User(id="user", google_subject="subject", email="owner@example.test")
    workspace = Workspace(id="workspace", name="Workspace")

    await service.answer(
        None,
        user=user,
        workspace=workspace,
        question="What was decided?",
        note_ids=["note-1"],
        retrieval_strategy=strategy,
    )

    assert assistant.calls[0]["retrieval_strategy"] == strategy


@pytest.mark.anyio
async def test_explicit_knowledge_strategy_skips_query_preprocessing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_preprocess(_prompt: str) -> None:
        raise AssertionError("Explicit strategy must bypass query preprocessing")

    monkeypatch.setattr(RetrievalStrategyRouter, "preprocess_answer_query", unexpected_preprocess)
    assistant = FakeAssistant(
        _reply(
            answer="The launch is approved.",
            citations=(Citation("chunk-1", "note-1", None, "note", "drive", "Plan", "rev-1"),),
        )
    )
    service = McpKnowledgeService(assistant=assistant)  # type: ignore[arg-type]

    result = await service.answer(
        None,
        user=User(id="user", google_subject="subject", email="owner@example.test"),
        workspace=Workspace(id="workspace", name="Workspace"),
        question="Summarize the entire launch plan.",
        note_ids=["note-1"],
        retrieval_strategy=RetrievalStrategy.TOPIC_HYBRID,
    )

    assert assistant.calls[0]["retrieval_strategy"] == RetrievalStrategy.TOPIC_HYBRID
    assert result.retrieval_strategy == RetrievalStrategy.TOPIC_HYBRID


@pytest.mark.anyio
async def test_knowledge_answer_reports_the_strategy_used_by_assistant() -> None:
    assistant = FakeAssistant(AssistantReply(
        "conversation", "run", "answer_from_notes", "answer", "The launch is approved.",
        (Citation("chunk-1", "note-1", None, "note", "drive", "Plan", "rev-1"),),
        None, None, retrieval_strategy=RetrievalStrategy.TOPIC_HYBRID,
    ))
    service = McpKnowledgeService(assistant=assistant)  # type: ignore[arg-type]

    result = await service.answer(
        None,
        user=User(id="user", google_subject="subject", email="owner@example.test"),
        workspace=Workspace(id="workspace", name="Workspace"),
        question="What was approved?", note_ids=["note-1"],
    )

    assert assistant.calls[0]["retrieval_strategy"] is None
    assert result.status == "answered"
    assert result.retrieval_strategy == RetrievalStrategy.TOPIC_HYBRID


@pytest.mark.anyio
async def test_knowledge_service_never_returns_uncited_or_unselected_evidence() -> None:
    unselected = Citation("chunk-2", "other-note", None, "note", "drive", "Other", "rev-1")
    assistant = FakeAssistant(_reply(answer="Unsupported", citations=(unselected,)))
    service = McpKnowledgeService(assistant=assistant)  # type: ignore[arg-type]
    user = User(id="user", google_subject="subject", email="owner@example.test")
    workspace = Workspace(id="workspace", name="Workspace")

    result = await service.answer(
        None,
        user=user,
        workspace=workspace,
        question="What was decided?",
        note_ids=["note-1"],
        retrieval_strategy=RetrievalStrategy.TOPIC_HYBRID,
    )  # type: ignore[arg-type]

    assert result.status == "no_evidence"
    assert result.answer is None
    assert result.citations == ()
