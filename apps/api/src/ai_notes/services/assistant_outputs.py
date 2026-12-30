"""Route-specific, content-free validation contracts for model output."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, ValidationError, model_validator

from ai_notes.services.assistant_routes import AssistantRoute


class CitationOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_ref: str = Field(min_length=1, max_length=80)
    name: str | None = Field(default=None, max_length=200)
    url: HttpUrl | None = None


class SectionPatchOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    section: str = Field(min_length=1, max_length=500)
    operation: Literal["add", "replace", "remove"]
    content: str = Field(default="", max_length=200_000)
    source_refs: list[str] = Field(default_factory=list, max_length=500)
    text_anchor: str | None = Field(default=None, min_length=8, max_length=20_000)


class ProposalOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    operation: Literal["create_note", "update_note", "trash_note"]
    target_id: str | None = Field(default=None, max_length=80)
    name: str | None = Field(default=None, max_length=500)
    content: str | None = Field(default=None, max_length=200_000)
    tag_ids: list[str] = Field(default_factory=list, max_length=100)
    preview: str = Field(max_length=4_000)
    reason: str = Field(max_length=4_000)
    source_refs: list[str] = Field(default_factory=list, max_length=500)
    patches: list[SectionPatchOutput] = Field(default_factory=list, max_length=200)


class AnswerOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["answer"]
    answer: str = Field(min_length=1, max_length=200_000)
    citations: list[CitationOutput] = Field(default_factory=list, max_length=500)
    proposal: None = None


class _ProposalRouteOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["proposal"]
    answer: None = None
    citations: list[CitationOutput] = Field(default_factory=list, max_length=500)
    proposal: ProposalOutput


class CreateNoteOutput(_ProposalRouteOutput):
    @model_validator(mode="after")
    def require_create_operation(self) -> "CreateNoteOutput":
        if self.proposal.operation != "create_note":
            raise ValueError("proposal operation must be create_note")
        if not self.proposal.name or not self.proposal.content:
            raise ValueError("create_note requires name and content")
        return self


class UpdateNoteOutput(_ProposalRouteOutput):
    @model_validator(mode="after")
    def require_update_operation(self) -> "UpdateNoteOutput":
        if self.proposal.operation != "update_note":
            raise ValueError("proposal operation must be update_note")
        if not self.proposal.target_id:
            raise ValueError("update_note requires target_id")
        return self


class RetrievalFilterOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_title: str | None = Field(default=None, max_length=500)
    section_topic: str | None = Field(default=None, max_length=500)
    has_equation: bool
    has_table: bool
    retrieval_path: Literal["broad_document", "topic_hybrid"]
    topics: list[str] = Field(default_factory=list, max_length=5)


class AnswerRetrievalOutput(BaseModel):
    """Answer-only evidence route and query metadata extracted by the provider."""

    model_config = ConfigDict(extra="forbid")

    document_title: str | None = Field(max_length=500)
    section_topic: str | None = Field(max_length=500)
    retrieval_path: Literal["qa_hybrid", "broad_document", "topic_hybrid"]
    topics: list[str] = Field(max_length=5)


class EvaluationRouterDecisionOutput(BaseModel):
    """One provider-selected route and retrieval filter for a frozen evaluation case."""

    model_config = ConfigDict(extra="forbid")

    task_id: str = Field(min_length=1, max_length=80)
    query_router_taken: Literal["answer_from_notes", "create_note"]
    retrieval_pipeline_taken: Literal["qa_hybrid", "broad_document", "topic_hybrid"]
    document_title: str | None = Field(default=None, max_length=500)
    section_topic: str | None = Field(default=None, max_length=500)
    has_equation: bool
    has_table: bool
    topics: list[str] = Field(default_factory=list, max_length=5)


class EvaluationRouterBatchOutput(BaseModel):
    """Typed batch response used only by the local retrieval evaluation harness."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["answer"]
    answer: str | None = None
    citations: list[CitationOutput] = Field(default_factory=list, max_length=1)
    proposal: None = None
    decisions: list[EvaluationRouterDecisionOutput] = Field(min_length=1, max_length=100)


class EvaluationUpdateActionOutput(BaseModel):
    """One grouped action for document chunks left unmapped during update evaluation."""

    model_config = ConfigDict(extra="forbid")

    document_chunk_ids: list[str] = Field(default_factory=list, max_length=100)
    action: Literal[
        "new_section",
        "discard",
        "discard_duplicate",
        "remap_to_existing_section",
        "new_note",
    ]


class EvaluationUpdateDecisionOutput(BaseModel):
    """One provider decision for a frozen update-flow evaluation case."""

    model_config = ConfigDict(extra="forbid")

    task_id: str = Field(min_length=1, max_length=80)
    new_note_creation: bool
    unmapped_actions: list[EvaluationUpdateActionOutput] = Field(
        default_factory=list, max_length=100
    )


class EvaluationUpdateBatchOutput(BaseModel):
    """Typed batch response used by the local update evaluation harness."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["answer"]
    answer: str | None = None
    citations: list[CitationOutput] = Field(default_factory=list, max_length=1)
    proposal: None = None
    decisions: list[EvaluationUpdateDecisionOutput] = Field(min_length=1, max_length=100)


class EvaluationMcpActionOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["create", "update"]
    note_name: str = Field(min_length=1, max_length=255)
    conversation_item_ids: list[str] = Field(max_length=100)


class EvaluationMcpDecisionOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: str = Field(min_length=1, max_length=80)
    actions: list[EvaluationMcpActionOutput] = Field(max_length=100)
    unmapped_conversation_item_ids: list[str] = Field(max_length=100)


class EvaluationMcpUpdateBatchOutput(BaseModel):
    """Typed batch response for local MCP-shaped update evaluation."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["answer"]
    answer: str | None = None
    citations: list[CitationOutput] = Field(default_factory=list, max_length=1)
    proposal: None = None
    decisions: list[EvaluationMcpDecisionOutput] = Field(min_length=1, max_length=100)


class UpdateItemExtractionOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    item_ref: str = Field(min_length=1, max_length=255)
    content: str = Field(default="", max_length=100_000)
    destination_note_names: list[str] = Field(default_factory=list, max_length=10)


class UpdateTargetExtractionOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["answer"]
    answer: None = None
    citations: list[CitationOutput] = Field(default_factory=list, max_length=1)
    proposal: None = None
    items: list[UpdateItemExtractionOutput] = Field(max_length=100)


class UnmappedUpdateAssignmentOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_ref: str = Field(min_length=1, max_length=255)
    destination_id: str = Field(min_length=1, max_length=255)


class UnmappedUpdateRoutingOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["answer"]
    answer: None = None
    citations: list[CitationOutput] = Field(default_factory=list, max_length=1)
    proposal: None = None
    assignments: list[UnmappedUpdateAssignmentOutput] = Field(max_length=500)


class RuleCombinationOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    instructions: list[str] = Field(default_factory=list, max_length=50)


class TopicSelectionOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    selected_topic_ids: list[str] = Field(default_factory=list, max_length=5)


class ChunkCardOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str = Field(min_length=1, max_length=80)
    description: str = Field(min_length=1, max_length=400)
    has_equation: bool = False
    has_table: bool = False
    importance: str = Field(pattern="^(core|supporting|boilerplate)$")
    coverage_roles: list[str] = Field(default_factory=list, max_length=4)
    topics: list[str] = Field(default_factory=list, max_length=5)


class ChunkCardsOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cards: list[ChunkCardOutput] = Field(default_factory=list, max_length=500)


RouteOutput = (
    AnswerOutput
    | CreateNoteOutput
    | UpdateNoteOutput
    | RetrievalFilterOutput
    | AnswerRetrievalOutput
    | EvaluationRouterBatchOutput
    | EvaluationUpdateBatchOutput
    | EvaluationMcpUpdateBatchOutput
    | UpdateTargetExtractionOutput
    | UnmappedUpdateRoutingOutput
)


def route_output_schema(route: AssistantRoute) -> type[BaseModel]:
    """Return the Pydantic schema authorized for the already-resolved route."""
    if route in {
        AssistantRoute.ANSWER_FROM_NOTES,
        AssistantRoute.GENERAL_ANSWER,
        AssistantRoute.COMBINED_ANSWER,
    }:
        return AnswerOutput
    if route == AssistantRoute.CREATE_RETRIEVAL_FILTER:
        return RetrievalFilterOutput
    if route == AssistantRoute.ANSWER_RETRIEVAL_ROUTER:
        return AnswerRetrievalOutput
    if route == AssistantRoute.EVALUATION_RETRIEVAL_ROUTER:
        return EvaluationRouterBatchOutput
    if route == AssistantRoute.EVALUATION_UPDATE:
        return EvaluationUpdateBatchOutput
    if route == AssistantRoute.EVALUATION_MCP_UPDATE:
        return EvaluationMcpUpdateBatchOutput
    if route == AssistantRoute.EXTRACT_UPDATE_TARGETS:
        return UpdateTargetExtractionOutput
    if route == AssistantRoute.ROUTE_UNMAPPED_UPDATE_CHUNKS:
        return UnmappedUpdateRoutingOutput
    if route in {AssistantRoute.CREATE_NOTE, AssistantRoute.MERGE_NOTE}:
        return CreateNoteOutput
    if route == AssistantRoute.UPDATE_NOTE:
        return UpdateNoteOutput
    raise ValueError(f"Unsupported assistant route: {route}")


def parse_route_output(*, route: AssistantRoute, raw_text: str) -> RouteOutput:
    """Parse only the schema authorized for the already-resolved route."""
    return route_output_schema(route).model_validate_json(raw_text)  # type: ignore[return-value]


def safe_validation_summary(error: ValidationError) -> str:
    """Describe schema failures without retaining model or source content."""
    details = [
        f"{'.'.join(str(part) for part in item['loc'])}: {item['type']}"
        for item in error.errors(include_input=False)[:5]
    ]
    return "; ".join(details) or "unknown_validation_error"
