"""
Unit tests for the Voice Command API services.

These tests do NOT require a Groq API key — they test the in-memory
task store, instruction router action execution, and schema validation.
"""

import pytest

from pydantic import ValidationError

from src.app.schemas.voice import (
    DeleteResult,
    InstructionPayload,
    Task,
    TaskCreate,
    TaskReplace,
    TaskUpdate,
    TranscribeFlowResponse,
)
from src.app.services.instruction_router import ActionExecutionError, execute_action
from src.app.services.task_store import TaskNotFoundError, clear, create, delete, get_all, get_by_id, replace, update


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def reset_store() -> None:
    """Reset the in-memory store before each test."""
    clear()


def _seed_tasks() -> None:
    create(TaskCreate(title="Buy milk"))
    create(TaskCreate(title="Walk dog"))
    create(TaskCreate(title="Read book", done=True))


# ---------------------------------------------------------------------------
# Task store
# ---------------------------------------------------------------------------


class TestTaskStore:
    def test_create_and_list(self) -> None:
        task = create(TaskCreate(title="Test task"))
        assert task.id == 1
        assert task.title == "Test task"
        assert task.done is False

        all_tasks = get_all()
        assert len(all_tasks) == 1
        assert all_tasks[0].id == 1

    def test_create_with_done(self) -> None:
        task = create(TaskCreate(title="Done task", done=True))
        assert task.done is True

    def test_get_by_id(self) -> None:
        _seed_tasks()
        task = get_by_id(2)
        assert task.title == "Walk dog"

    def test_get_by_id_not_found(self) -> None:
        with pytest.raises(TaskNotFoundError, match="Task with id 999 not found"):
            get_by_id(999)

    def test_replace(self) -> None:
        _seed_tasks()
        replaced = replace(1, TaskReplace(title="Buy oat milk", done=True))
        assert replaced.id == 1
        assert replaced.title == "Buy oat milk"
        assert replaced.done is True

        # Verify stored
        stored = get_by_id(1)
        assert stored.title == "Buy oat milk"

    def test_replace_not_found(self) -> None:
        with pytest.raises(TaskNotFoundError):
            replace(999, TaskReplace(title="Nope", done=False))

    def test_update_partial_title(self) -> None:
        _seed_tasks()
        updated = update(2, TaskUpdate(title="Walk the dog daily"))
        assert updated.id == 2
        assert updated.title == "Walk the dog daily"
        assert updated.done is False  # unchanged

    def test_update_partial_done(self) -> None:
        _seed_tasks()
        updated = update(1, TaskUpdate(done=True))
        assert updated.done is True
        assert updated.title == "Buy milk"  # unchanged

    def test_update_both(self) -> None:
        _seed_tasks()
        updated = update(3, TaskUpdate(title="Read more books", done=False))
        assert updated.title == "Read more books"
        assert updated.done is False

    def test_update_not_found(self) -> None:
        with pytest.raises(TaskNotFoundError):
            update(999, TaskUpdate(title="Nope"))

    def test_delete(self) -> None:
        _seed_tasks()
        delete(2)
        all_tasks = get_all()
        assert len(all_tasks) == 2
        with pytest.raises(TaskNotFoundError):
            get_by_id(2)

    def test_delete_not_found(self) -> None:
        with pytest.raises(TaskNotFoundError):
            delete(999)

    def test_auto_increment_id(self) -> None:
        t1 = create(TaskCreate(title="One"))
        t2 = create(TaskCreate(title="Two"))
        t3 = create(TaskCreate(title="Three"))
        assert t1.id == 1
        assert t2.id == 2
        assert t3.id == 3

    def test_clear(self) -> None:
        _seed_tasks()
        assert len(get_all()) == 3
        clear()
        assert get_all() == []

    def test_get_all_returns_copy(self) -> None:
        clear()
        create(TaskCreate(title="A"))
        result1 = get_all()
        clear()
        result2 = get_all()
        # result1 should still have the old data (defensive copy)
        assert len(result1) == 1
        assert len(result2) == 0


# ---------------------------------------------------------------------------
# Instruction router — execute_action (no Groq call)
# ---------------------------------------------------------------------------


class TestExecuteAction:
    def test_list_tasks(self) -> None:
        _seed_tasks()
        result = execute_action(
            InstructionPayload(endpoint="/tasks", method="GET", params={})
        )
        assert isinstance(result, list)
        assert len(result) == 3

    def test_create_task(self) -> None:
        result = execute_action(
            InstructionPayload(endpoint="/tasks", method="POST", params={"title": "New task"})
        )
        assert isinstance(result, Task)
        assert result.title == "New task"
        assert result.id == 1

    def test_create_task_missing_title(self) -> None:
        with pytest.raises(ActionExecutionError, match="non-empty 'title'"):
            execute_action(
                InstructionPayload(endpoint="/tasks", method="POST", params={})
            )

    def test_replace_task(self) -> None:
        _seed_tasks()
        result = execute_action(
            InstructionPayload(
                endpoint="/tasks",
                method="PUT",
                params={"task_id": 1, "title": "Replaced", "done": True},
            )
        )
        assert isinstance(result, Task)
        assert result.title == "Replaced"
        assert result.done is True

    def test_replace_missing_title(self) -> None:
        _seed_tasks()
        with pytest.raises(ActionExecutionError, match="non-empty 'title'"):
            execute_action(
                InstructionPayload(
                    endpoint="/tasks",
                    method="PUT",
                    params={"task_id": 1, "done": True},
                )
            )

    def test_patch_mark_done(self) -> None:
        _seed_tasks()
        result = execute_action(
            InstructionPayload(
                endpoint="/tasks",
                method="PATCH",
                params={"task_id": 1, "done": True},
            )
        )
        assert isinstance(result, Task)
        assert result.done is True
        assert result.title == "Buy milk"  # unchanged

    def test_patch_rename(self) -> None:
        _seed_tasks()
        result = execute_action(
            InstructionPayload(
                endpoint="/tasks",
                method="PATCH",
                params={"task_id": 2, "title": "Walk the husky"},
            )
        )
        assert isinstance(result, Task)
        assert result.title == "Walk the husky"

    def test_delete_task(self) -> None:
        _seed_tasks()
        result = execute_action(
            InstructionPayload(
                endpoint="/tasks",
                method="DELETE",
                params={"task_id": 1},
            )
        )
        assert isinstance(result, DeleteResult)
        assert result.task_id == 1
        assert len(get_all()) == 2

    def test_delete_not_found(self) -> None:
        with pytest.raises(TaskNotFoundError):
            execute_action(
                InstructionPayload(
                    endpoint="/tasks",
                    method="DELETE",
                    params={"task_id": 999},
                )
            )

    def test_missing_task_id_on_mutate(self) -> None:
        with pytest.raises(ActionExecutionError, match="'task_id' in params"):
            execute_action(
                InstructionPayload(endpoint="/tasks", method="DELETE", params={})
            )

    def test_unknown_endpoint(self) -> None:
        with pytest.raises(ActionExecutionError, match="Unknown endpoint"):
            execute_action(
                InstructionPayload(endpoint="/unknown", method="GET", params={})
            )


# ---------------------------------------------------------------------------
# Schema validation
# ---------------------------------------------------------------------------


class TestSchemas:
    def test_task_create_valid(self) -> None:
        t = TaskCreate(title="Hello")
        assert t.title == "Hello"
        assert t.done is False

    def test_task_create_empty_title_raises(self) -> None:
        with pytest.raises(ValueError):
            TaskCreate(title="")

    def test_task_replace_valid(self) -> None:
        t = TaskReplace(title="Hello", done=True)
        assert t.done is True

    def test_task_update_optional(self) -> None:
        t = TaskUpdate(title="New title")
        assert t.done is None

    def test_task_update_empty(self) -> None:
        t = TaskUpdate()
        assert t.title is None
        assert t.done is None

    def test_instruction_payload_valid(self) -> None:
        p = InstructionPayload(endpoint="/tasks", method="POST", params={"title": "Test"})
        assert p.endpoint == "/tasks"
        assert p.params["title"] == "Test"

    def test_transcribe_flow_response_with_task(self) -> None:
        t = Task(id=1, title="Test", done=False)
        r = TranscribeFlowResponse(
            transcription="add test",
            instruction=InstructionPayload(endpoint="/tasks", method="POST", params={"title": "Test"}),
            result=t,
        )
        assert r.result.title == "Test"

    def test_transcribe_flow_response_with_list(self) -> None:
        t = [Task(id=1, title="A", done=False), Task(id=2, title="B", done=True)]
        r = TranscribeFlowResponse(
            transcription="list tasks",
            instruction=InstructionPayload(endpoint="/tasks", method="GET", params={}),
            result=t,
        )
        assert len(r.result) == 2

    def test_transcribe_flow_response_with_delete_result(self) -> None:
        d = DeleteResult(task_id=5)
        r = TranscribeFlowResponse(
            transcription="delete task 5",
            instruction=InstructionPayload(endpoint="/tasks", method="DELETE", params={"task_id": 5}),
            result=d,
        )
        assert r.result.task_id == 5
        assert r.result.deleted is True