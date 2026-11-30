"""In-memory task store with thread-safe CRUD operations."""

import threading
from typing import Iterator

from src.app.schemas.voice import Task, TaskCreate, TaskReplace, TaskUpdate


class TaskNotFoundError(Exception):
    """Raised when a task with the given ID does not exist."""

    def __init__(self, task_id: int) -> None:
        self.task_id = task_id
        super().__init__(f"Task with id {task_id} not found")


_tasks: list[Task] = []
_next_id: int = 1
_lock = threading.Lock()


def _next_task_id() -> int:
    global _next_id
    tid = _next_id
    _next_id += 1
    return tid


def get_all() -> list[Task]:
    with _lock:
        return list(_tasks)


def get_by_id(task_id: int) -> Task:
    with _lock:
        idx = _find_index(task_id)
        return _tasks[idx]


def create(payload: TaskCreate) -> Task:
    task = Task(id=_next_task_id(), title=payload.title, done=payload.done)
    with _lock:
        _tasks.append(task)
    return task


def _find_index(task_id: int) -> int:
    for i, t in enumerate(_tasks):
        if t.id == task_id:
            return i
    raise TaskNotFoundError(task_id)


def replace(task_id: int, payload: TaskReplace) -> Task:
    with _lock:
        idx = _find_index(task_id)
        task = Task(id=task_id, title=payload.title, done=payload.done)
        _tasks[idx] = task
    return task


def update(task_id: int, payload: TaskUpdate) -> Task:
    with _lock:
        idx = _find_index(task_id)
        existing = _tasks[idx]
        task = Task(
            id=task_id,
            title=payload.title if payload.title is not None else existing.title,
            done=payload.done if payload.done is not None else existing.done,
        )
        _tasks[idx] = task
    return task


def delete(task_id: int) -> None:
    with _lock:
        idx = _find_index(task_id)
        _tasks.pop(idx)


def clear() -> None:
    """Reset the store (useful for testing)."""
    global _next_id
    with _lock:
        _tasks.clear()
        _next_id = 1