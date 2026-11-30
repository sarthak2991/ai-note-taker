# ruff: noqa: E501

import pytest
from pydantic import ValidationError

from ai_notes.services.assistant_outputs import (
    AnswerOutput,
    CreateNoteOutput,
    EvaluationRouterBatchOutput,
    RetrievalFilterOutput,
    UpdateNoteOutput,
    parse_route_output,
)
from ai_notes.services.assistant_routes import AssistantRoute


def test_answer_output_rejects_extra_fields_and_invalid_urls() -> None:
    with pytest.raises(ValidationError):
        AnswerOutput.model_validate({"kind": "answer", "answer": "ok", "proposal": None, "extra": 1})
    with pytest.raises(ValidationError):
        AnswerOutput.model_validate({"kind": "answer", "answer": "ok", "proposal": None, "citations": [{"source_ref": "web-1", "url": "not-a-url"}]})


def test_create_and_update_outputs_enforce_route_operations() -> None:
    with pytest.raises(ValidationError):
        CreateNoteOutput.model_validate({"kind": "proposal", "answer": None, "citations": [], "proposal": {"operation": "update_note", "target_id": "n", "name": "N", "content": "# N", "tag_ids": [], "preview": "p", "reason": "r"}})
    with pytest.raises(ValidationError):
        UpdateNoteOutput.model_validate({"kind": "proposal", "answer": None, "citations": [], "proposal": {"operation": "update_note", "target_id": None, "name": None, "content": None, "tag_ids": [], "preview": "p", "reason": "r", "patches": [{"section": "A", "operation": "unknown", "content": ""}]}})


def test_route_outputs_accept_minimal_prompt_contracts() -> None:
    create = parse_route_output(
        route=AssistantRoute.CREATE_NOTE,
        raw_text='{"kind":"proposal","proposal":{"operation":"create_note","name":"Plan","content":"# Plan","preview":"Create plan","reason":"Requested","source_refs":[]}}',
    )
    update = parse_route_output(
        route=AssistantRoute.UPDATE_NOTE,
        raw_text='{"kind":"proposal","proposal":{"operation":"update_note","target_id":"note-1","preview":"Update plan","reason":"Requested","source_refs":[],"patches":[{"section":"Plan","operation":"replace","content":"Revised"}]}}',
    )

    assert create.answer is None
    assert create.citations == []
    assert update.answer is None
    assert update.citations == []


def test_retrieval_filters_have_only_approved_values() -> None:
    value = RetrievalFilterOutput.model_validate({"document_title": None, "section_topic": "Topic", "has_equation": False, "has_table": True, "retrieval_path": "topic_hybrid", "topics": ["Topic"]})
    assert value.retrieval_path == "topic_hybrid"
    with pytest.raises(ValidationError):
        RetrievalFilterOutput.model_validate({"document_title": None, "section_topic": None, "has_equation": False, "has_table": False, "retrieval_path": "all_documents"})


def test_create_retrieval_filter_route_parses_only_filter_json() -> None:
    output = parse_route_output(
        route=AssistantRoute.CREATE_RETRIEVAL_FILTER,
        raw_text='{"document_title":"Attention is all you need","section_topic":null,"has_equation":false,"has_table":false,"retrieval_path":"broad_document","topics":["attention"]}',
    )

    assert isinstance(output, RetrievalFilterOutput)
    assert output.document_title == "Attention is all you need"


def test_evaluation_router_batch_requires_typed_decisions() -> None:
    output = parse_route_output(
        route=AssistantRoute.EVALUATION_RETRIEVAL_ROUTER,
        raw_text=(
            '{"kind":"answer","answer":null,"citations":[],"proposal":null,'
            '"decisions":[{"task_id":"Q1","query_router_taken":"create_note",'
            '"retrieval_pipeline_taken":"strict_metadata","document_title":null,'
            '"section_topic":null,"has_equation":true,"has_table":false}]}'
        ),
    )

    assert isinstance(output, EvaluationRouterBatchOutput)
    assert output.decisions[0].has_equation is True
