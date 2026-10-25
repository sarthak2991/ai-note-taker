from enum import StrEnum
from typing import Protocol


class AssistantRoute(StrEnum):
    SEARCH_NOTES = "search_notes"
    ANSWER_FROM_NOTES = "answer_from_notes"
    SUMMARIZE = "summarize"
    EXTRACT_TASKS = "extract_tasks"
    CREATE_NOTE = "create_note"
    UPDATE_NOTE = "update_note"
    TRASH_NOTE = "trash_note"
    ORGANIZE_NOTES = "organize_notes"
    MANAGE_TOPICS = "manage_topics"
    UNSUPPORTED = "unsupported"


class SemanticAssistantRouter(Protocol):
    def route(self, prompt: str) -> object | None: ...


class AssistantQueryRouter:
    """Conservative intent mapper; explicit routes always win."""

    def __init__(self, semantic_router: SemanticAssistantRouter | None = None) -> None:
        self.semantic_router = semantic_router

    def route(self, prompt: str, explicit_route: str | None = None) -> AssistantRoute:
        if explicit_route:
            try:
                return AssistantRoute(explicit_route)
            except ValueError:
                return AssistantRoute.UNSUPPORTED

        if self.semantic_router is not None:
            try:
                decision = self.semantic_router.route(prompt)
                route = getattr(decision, "route", None)
                if isinstance(route, AssistantRoute):
                    return route
            except Exception:
                # Keyword routing remains available when local ML is unavailable or malformed.
                pass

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
