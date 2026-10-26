from enum import StrEnum


class AssistantRoute(StrEnum):
    SEARCH_NOTES = "search_notes"
    ANSWER_FROM_NOTES = "answer_from_notes"
    GENERAL_ANSWER = "general_answer"
    COMBINED_ANSWER = "combined_answer"
    SUMMARIZE = "summarize"
    EXTRACT_TASKS = "extract_tasks"
    CREATE_NOTE = "create_note"
    UPDATE_NOTE = "update_note"
    TRASH_NOTE = "trash_note"
    ORGANIZE_NOTES = "organize_notes"
    MANAGE_TOPICS = "manage_topics"
    UNSUPPORTED = "unsupported"


class AssistantQueryRouter:
    """Explicit-action and conservative keyword intent mapper."""

    def route(self, prompt: str, explicit_route: str | None = None) -> AssistantRoute:
        if explicit_route:
            try:
                return AssistantRoute(explicit_route)
            except ValueError:
                return AssistantRoute.UNSUPPORTED

        normalized = " ".join(prompt.strip().casefold().split())
        if any(value in normalized for value in ("trash this", "delete this", "remove this note")):
            return AssistantRoute.TRASH_NOTE
        if any(value in normalized for value in ("create a note", "create new note", "new note")):
            return AssistantRoute.CREATE_NOTE
        if any(value in normalized for value in ("update this", "edit this", "rewrite this")):
            return AssistantRoute.UPDATE_NOTE
        if "topic" in normalized and any(
            value in normalized for value in ("create", "add", "manage")
        ):
            return AssistantRoute.MANAGE_TOPICS
        if any(value in normalized for value in ("tag this", "organize this", "assign tag")):
            return AssistantRoute.ORGANIZE_NOTES
        if any(value in normalized for value in ("summarize", "summary", "key points")):
            return AssistantRoute.SUMMARIZE
        if any(value in normalized for value in ("extract tasks", "action items", "todo")):
            return AssistantRoute.EXTRACT_TASKS
        if any(value in normalized for value in ("search", "find notes", "look for notes")):
            return AssistantRoute.SEARCH_NOTES
        return AssistantRoute.ANSWER_FROM_NOTES
