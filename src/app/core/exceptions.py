"""Custom application exceptions and FastAPI exception handlers."""

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from src.app.services.instruction_router import ActionExecutionError
from src.app.services.groq_client import InstructionRoutingError, TranscriptionError
from src.app.services.task_store import TaskNotFoundError


def register_exception_handlers(app: FastAPI) -> None:
    """Attach global exception handlers to a FastAPI application."""

    @app.exception_handler(TaskNotFoundError)
    async def task_not_found_handler(
        request: Request, exc: TaskNotFoundError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=404,
            content={"detail": str(exc)},
        )

    @app.exception_handler(ActionExecutionError)
    async def action_execution_handler(
        request: Request, exc: ActionExecutionError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=400,
            content={"detail": str(exc)},
        )

    @app.exception_handler(InstructionRoutingError)
    async def instruction_routing_handler(
        request: Request, exc: InstructionRoutingError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "detail": "Failed to parse command. Please try rephrasing.",
                "debug": str(exc),
            },
        )

    @app.exception_handler(TranscriptionError)
    async def transcription_handler(
        request: Request, exc: TranscriptionError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=400,
            content={"detail": str(exc)},
        )