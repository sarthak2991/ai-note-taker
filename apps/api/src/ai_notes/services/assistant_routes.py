from enum import StrEnum


class AssistantRoute(StrEnum):
    """Typed operations supported by the assistant service."""

    SEARCH_NOTES = "search_notes"
    ANSWER_FROM_NOTES = "answer_from_notes"
    GENERAL_ANSWER = "general_answer"
    COMBINED_ANSWER = "combined_answer"
    SUMMARIZE = "summarize"
    EXTRACT_TASKS = "extract_tasks"
    CREATE_NOTE = "create_note"
    MERGE_NOTE = "merge_note"
    UPDATE_NOTE = "update_note"
    TRASH_NOTE = "trash_note"
    ORGANIZE_NOTES = "organize_notes"
    MANAGE_TOPICS = "manage_topics"
