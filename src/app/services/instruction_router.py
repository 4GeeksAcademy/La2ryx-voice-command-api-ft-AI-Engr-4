"""Orchestrates the voice-to-action flow: transcribe → route → execute."""

from typing import Any

from src.app.schemas.voice import (
    DeleteResult,
    InstructionPayload,
    TaskCreate,
    TaskReplace,
    TaskUpdate,
)
from src.app.services import task_store
from src.app.services.groq_client import InstructionRoutingError, route_instruction

# ---------------------------------------------------------------------------
# Routing resolution
# ---------------------------------------------------------------------------


async def resolve_instruction(transcription: str) -> InstructionPayload:
    """Send text to the LLM and return a validated InstructionPayload.

    Retries once on failure.
    """
    try:
        raw = await route_instruction(transcription)
    except InstructionRoutingError:
        raw = await route_instruction(transcription)

    return InstructionPayload(
        endpoint=raw["endpoint"],
        method=raw["method"],
        params=raw.get("params", {}),
    )


# ---------------------------------------------------------------------------
# Action execution
# ---------------------------------------------------------------------------


def execute_action(payload: InstructionPayload) -> Any:
    """Execute the CRUD action described by an InstructionPayload.

    Returns the result (Task, list[Task], or status dict).
    """
    endpoint = payload.endpoint.rstrip("/")
    method = payload.method.upper()
    params = payload.params or {}

    if endpoint == "/tasks":
        return _route_tasks_action(method, params)

    raise ActionExecutionError(
        f"Unknown endpoint '{payload.endpoint}'. Supported: /tasks"
    )


def _route_tasks_action(method: str, params: dict[str, Any]) -> Any:
    if method == "GET":
        return task_store.get_all()

    if method == "POST":
        title = params.get("title", "")
        if not title or not isinstance(title, str):
            raise ActionExecutionError(
                "POST /tasks requires a non-empty 'title' in params"
            )
        done = bool(params.get("done", False))
        return task_store.create(TaskCreate(title=title, done=done))

    task_id = params.get("task_id")
    if task_id is None:
        raise ActionExecutionError(
            f"{method} /tasks/{{task_id}} requires 'task_id' in params"
        )
    task_id = int(task_id)

    if method == "PUT":
        title = params.get("title", "")
        if not title or not isinstance(title, str):
            raise ActionExecutionError(
                "PUT /tasks/{task_id} requires a non-empty 'title' in params"
            )
        done = bool(params.get("done", False))
        return task_store.replace(task_id, TaskReplace(title=title, done=done))

    if method == "PATCH":
        title = params.get("title")
        done = params.get("done")
        return task_store.update(
            task_id,
            TaskUpdate(
                title=title if isinstance(title, str) else None,
                done=done if isinstance(done, bool) else None,
            ),
        )

    if method == "DELETE":
        task_store.delete(task_id)
        return DeleteResult(task_id=task_id)

    raise ActionExecutionError(f"Unsupported HTTP method '{method}' for /tasks")


class ActionExecutionError(Exception):
    """Raised when an instruction cannot be executed."""