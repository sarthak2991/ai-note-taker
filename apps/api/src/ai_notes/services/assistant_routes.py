from enum import StrEnum


class AssistantRoute(StrEnum):
    """Typed operations supported by the assistant service."""

    ANSWER_FROM_NOTES = "answer_from_notes"
    GENERAL_ANSWER = "general_answer"
    COMBINED_ANSWER = "combined_answer"
    CREATE_NOTE = "create_note"
    CREATE_RETRIEVAL_FILTER = "create_retrieval_filter"
    ANSWER_RETRIEVAL_ROUTER = "answer_retrieval_router"
    EVALUATION_RETRIEVAL_ROUTER = "evaluation_retrieval_router"
    EVALUATION_UPDATE = "evaluation_update"
    EVALUATION_MCP_UPDATE = "evaluation_mcp_update"
    MERGE_NOTE = "merge_note"
    UPDATE_NOTE = "update_note"
    EXTRACT_UPDATE_TARGETS = "extract_update_targets"
    ROUTE_UNMAPPED_UPDATE_CHUNKS = "route_unmapped_update_chunks"
    TRASH_NOTE = "trash_note"
