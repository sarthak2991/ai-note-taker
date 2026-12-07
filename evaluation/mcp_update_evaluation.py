"""Local evaluation of MCP-shaped Add-to-Notes conversation cases."""

from __future__ import annotations

import json
import logging
import sys
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for source_root in (PROJECT_ROOT, PROJECT_ROOT / "apps/api/src"):
    if str(source_root) not in sys.path:
        sys.path.insert(0, str(source_root))

from ai_notes.integrations.generative_ai import BestFitGenerativeAiProvider
from ai_notes.services.assistant_outputs import EvaluationMcpUpdateBatchOutput
from ai_notes.services.assistant_routes import AssistantRoute

logger = logging.getLogger(__name__)
MAX_COMPLETION_TOKENS = 4096
SAFETY_MARGIN_TOKENS = 512


def load_cases(path: Path, *, limit: int | None = None) -> list[dict[str, Any]]:
    """Read MCP-valid Q&A cases and validate without changing the gold file."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not payload:
        raise ValueError("mcp_evaluation_dataset_must_contain_cases")
    if limit is not None and limit < 1:
        raise ValueError("mcp_evaluation_case_limit_must_be_positive")
    rows = payload[:limit] if limit is not None else payload
    seen_tasks: set[str] = set()
    for row in rows:
        if not isinstance(row, dict) or not {
            "task_id", "test_case", "available_notes", "tool_call_query",
            "conversation_items", "expected_actions",
            "expected_unmapped_conversation_items",
        } <= row.keys():
            raise ValueError("mcp_evaluation_case_schema_invalid")
        task_id = str(row["task_id"])
        if task_id in seen_tasks:
            raise ValueError(f"duplicate_mcp_evaluation_task_id:{task_id}")
        seen_tasks.add(task_id)
        if not isinstance(row["conversation_items"], list) or not isinstance(
            row.get("mcp_items"), list
        ):
            raise ValueError(f"mcp_evaluation_items_must_be_lists:{task_id}")
        item_ids: set[str] = set()
        for item in row["conversation_items"]:
            if not isinstance(item, dict) or not {"item_id", "role", "content"} <= item.keys():
                raise ValueError(f"mcp_conversation_trace_schema_invalid:{task_id}")
            item_id = str(item["item_id"])
            if item_id in item_ids:
                raise ValueError(f"duplicate_mcp_conversation_item_id:{task_id}:{item_id}")
            item_ids.add(item_id)
        mcp_item_ids: set[str] = set()
        for item in row["mcp_items"]:
            if not isinstance(item, dict) or not {
                "item_id", "source_item_ids", "source_label", "role", "origin",
                "question", "answer", "content"
            } <= item.keys():
                raise ValueError(f"mcp_content_item_schema_invalid:{task_id}")
            if not item["origin"] or not item["source_label"]:
                raise ValueError(f"mcp_content_item_origin_required:{task_id}")
            if not isinstance(item["source_item_ids"], list) or not item["source_item_ids"]:
                raise ValueError(f"mcp_content_item_sources_required:{task_id}")
            if not set(map(str, item["source_item_ids"])) <= item_ids:
                raise ValueError(f"mcp_content_item_source_unknown:{task_id}")
            if not isinstance(item["question"], str) or not isinstance(item["answer"], str):
                raise ValueError(f"mcp_content_item_question_answer_required:{task_id}")
            if (item["question"] is None) != (item["answer"] is None):
                raise ValueError(f"mcp_content_question_answer_pair_invalid:{task_id}")
            expected_content = f"Question:\n{item['question']}\n\nAnswer:\n{item['answer']}"
            if item["content"] != expected_content:
                raise ValueError(f"mcp_content_item_rendering_invalid:{task_id}")
            item_id = str(item["item_id"])
            if item_id in mcp_item_ids:
                raise ValueError(f"duplicate_mcp_content_item_id:{task_id}:{item_id}")
            mcp_item_ids.add(item_id)
    return rows


def _estimator(provider: Any) -> Any:
    wrapped = getattr(provider, "provider", provider)
    if isinstance(wrapped, BestFitGenerativeAiProvider):
        return wrapped
    return wrapped


def _estimate_input_tokens(provider: Any, kwargs: dict[str, Any]) -> int:
    estimator = _estimator(provider)
    estimate: Callable[..., int] | None = getattr(estimator, "estimate_input_tokens", None)
    if callable(estimate):
        return int(estimate(**kwargs))
    estimate = getattr(estimator, "_estimate", None)
    if callable(estimate):
        return int(estimate(kwargs))
    # Conservative fallback matches BestFitGenerativeAiProvider's JSON estimate.
    serialized = json.dumps(
        {
            "prompt": kwargs["prompt"],
            "route": str(kwargs["route"]),
            "instructions": [],
            "conversation": [],
            "sources": [],
        },
        ensure_ascii=False,
    )
    return max(1, len(serialized) // 4)


def _input_capacity(provider: Any, completion_tokens: int) -> int:
    estimator = _estimator(provider)
    capability = getattr(estimator, "create_input_token_capacity", None)
    if callable(capability):
        return int(
            capability(
                completion_tokens=completion_tokens,
                safety_margin_tokens=SAFETY_MARGIN_TOKENS,
            )
        )
    # Providers without a capacity method use their declared context window.
    children = getattr(estimator, "providers", None)
    if children:
        capacities = [
            _input_capacity(child, completion_tokens) for child in children
        ]
        return max(capacities, default=0)
    context_window = int(getattr(estimator, "context_window_tokens", 0))
    return max(0, context_window - completion_tokens - SAFETY_MARGIN_TOKENS)


def _prompt(cases: list[dict[str, Any]]) -> str:
    return json.dumps(
        {
            "cases": [
                {
                    "task_id": row["task_id"],
                    "instruction": row["tool_call_query"],
                    "available_notes": row["available_notes"],
                    "items": [
                        {
                            "item_id": item["item_id"],
                            "source_item_ids": item["source_item_ids"],
                            "question": item["question"],
                            "answer": item["answer"],
                            "content": item["content"],
                        }
                        for item in row["mcp_items"]
                    ],
                }
                for row in cases
            ]
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )


def pack_cases(
    cases: list[dict[str, Any]],
    *,
    provider: Any,
    max_completion_tokens: int = MAX_COMPLETION_TOKENS,
) -> list[list[dict[str, Any]]]:
    """Greedily pack whole cases to the provider's input/completion capacity."""
    batches: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for case in cases:
        candidate = [*current, case]
        completion = min(max_completion_tokens, max(512, 128 * len(candidate)))
        kwargs = {"prompt": _prompt(candidate), "route": AssistantRoute.EVALUATION_MCP_UPDATE,
                  "sources": [], "instructions": [], "conversation_context": [],
                  "max_completion_tokens": completion}
        estimated = _estimate_input_tokens(provider, kwargs)
        capacity = _input_capacity(provider, completion)
        if current and estimated > capacity:
            batches.append(current)
            current = [case]
            candidate = current
            completion = min(max_completion_tokens, 512)
            kwargs["prompt"] = _prompt(candidate)
            kwargs["max_completion_tokens"] = completion
            estimated = _estimate_input_tokens(provider, kwargs)
            capacity = _input_capacity(provider, completion)
        if estimated > capacity:
            raise ValueError(f"mcp_evaluation_case_exceeds_provider_capacity:{case['task_id']}")
        current = candidate
    if current:
        batches.append(current)
    return batches


def _expected(row: Mapping[str, Any]) -> tuple[set[tuple[str, str, str]], set[str]]:
    actions = {
        (
            str(action["action"]),
            str(action["note_name"]),
            str(item_id),
        )
        for action in row["expected_actions"]
        for item_id in action["conversation_item_ids"]
    }
    unmapped = {str(item_id) for item_id in row["expected_unmapped_conversation_items"]}
    return actions, unmapped


def _write_results(path: Path, result: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    temp.replace(path)


async def evaluate_dataset(
    *,
    dataset_path: Path,
    output_path: Path,
    provider: Any,
    api_keys: dict[str, str] | None = None,
    case_limit: int | None = None,
    max_completion_tokens: int = MAX_COMPLETION_TOKENS,
) -> list[dict[str, Any]]:
    """Run local provider evaluation; result output is always separate from gold."""
    if dataset_path.resolve() == output_path.resolve():
        raise ValueError("mcp_evaluation_output_must_be_separate_from_gold")
    rows = load_cases(dataset_path, limit=case_limit)
    batches = pack_cases(rows, provider=provider, max_completion_tokens=max_completion_tokens)
    results: list[dict[str, Any]] = []
    for batch in batches:
        completion = min(max_completion_tokens, max(512, 128 * len(batch)))
        kwargs = {
            "prompt": _prompt(batch),
            "route": AssistantRoute.EVALUATION_MCP_UPDATE,
            "sources": [],
            "instructions": [],
            "safety_identifier": "local-mcp-update-evaluation",
            "allow_general_knowledge": False,
            "max_completion_tokens": completion,
        }
        if api_keys:
            kwargs["api_keys"] = api_keys
        response = await provider.generate(**kwargs)
        output = EvaluationMcpUpdateBatchOutput.model_validate_json(response.answer or "")
        expected_ids = {str(row["task_id"]) for row in batch}
        actual_by_id = {decision.task_id: decision for decision in output.decisions}
        if len(actual_by_id) != len(output.decisions) or set(actual_by_id) != expected_ids:
            raise ValueError("mcp_evaluation_provider_task_ids_invalid")
        for row in batch:
            decision = actual_by_id[str(row["task_id"])]
            predicted = {
                (action.action, action.note_name, item_id)
                for action in decision.actions
                for item_id in action.conversation_item_ids
            }
            predicted_unmapped = set(decision.unmapped_conversation_item_ids)
            expected_actions, expected_unmapped = _expected(row)
            results.append({
                "task_id": row["task_id"],
                "test_case": row["test_case"],
                "expected_actions": row["expected_actions"],
                "actual_actions": [
                    {"action": action, "note_name": name, "conversation_item_ids": [item_id]}
                    for action, name, item_id in sorted(predicted)
                ],
                "expected_unmapped_conversation_item_ids": sorted(expected_unmapped),
                "actual_unmapped_conversation_item_ids": sorted(predicted_unmapped),
                "actions_match": predicted == expected_actions,
                "unmapped_match": predicted_unmapped == expected_unmapped,
            })
    _write_results(output_path, {
        "format_version": 1,
        "dataset": str(dataset_path),
        "case_count": len(results),
        "batch_case_counts": [len(batch) for batch in batches],
        "action_matches": sum(bool(row["actions_match"]) for row in results),
        "unmapped_matches": sum(bool(row["unmapped_match"]) for row in results),
        "results": results,
    })
    logger.info("MCP update evaluation completed scope=system operation_id=mcp_update_evaluation case_count=%s batch_count=%s",
                len(results), len(batches))
    return results
