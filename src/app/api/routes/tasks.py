from fastapi import APIRouter, status

from src.app.schemas.voice import Task, TaskCreate, TaskReplace, TaskUpdate
from src.app.services import task_store

router = APIRouter(prefix="/tasks", tags=["tasks"])


@router.get("", response_model=list[Task])
def get_tasks() -> list[Task]:
    return task_store.get_all()


@router.get("/{task_id}", response_model=Task)
def get_task(task_id: int) -> Task:
    return task_store.get_by_id(task_id)


@router.post("", response_model=Task, status_code=status.HTTP_201_CREATED)
def create_task(payload: TaskCreate) -> Task:
    return task_store.create(payload)


@router.put("/{task_id}", response_model=Task)
def replace_task(task_id: int, payload: TaskReplace) -> Task:
    return task_store.replace(task_id, payload)


@router.patch("/{task_id}", response_model=Task)
def update_task(task_id: int, payload: TaskUpdate) -> Task:
    return task_store.update(task_id, payload)


@router.delete("/{task_id}")
def delete_task(task_id: int) -> dict[str, bool]:
    task_store.delete(task_id)
    return {"ok": True}
