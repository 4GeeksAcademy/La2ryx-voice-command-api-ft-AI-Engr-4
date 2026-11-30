import json
import logging
from typing import Any

from fastapi import APIRouter, File, Form, Request, UploadFile
from pydantic import BaseModel

from src.app.schemas.voice import InstructionPayload, TranscribeFlowResponse
from src.app.services.groq_client import transcribe_audio
from src.app.services.instruction_router import (
    ActionExecutionError,
    execute_action,
    resolve_instruction,
)
from src.app.utils.language import normalize_transcription_language

logger = logging.getLogger(__name__)

router = APIRouter(tags=["transcribe"])

# Max audio file size: ~2 MB (20 seconds of high-quality WebM ~= 300-500 KB typically,
# but we set a generous limit)
MAX_AUDIO_BYTES = 10 * 1024 * 1024  # 10 MB

# Allowed audio MIME types
ALLOWED_AUDIO_TYPES = frozenset({
    "audio/webm",
    "audio/mp4",
    "audio/ogg",
    "audio/wav",
    "audio/mpeg",
    "audio/flac",
    "audio/x-m4a",
})


@router.get("/health")
async def healthcheck() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/transcribe", response_model=TranscribeFlowResponse)
async def transcribe_and_run_flow(
    request: Request,
    file: UploadFile | None = File(default=None),
    transcription: str | None = Form(default=None),
    language: str | None = Form(default=None),
) -> TranscribeFlowResponse:
    """Accept either:

    - ``multipart/form-data`` with an audio ``file`` (recorded mode)
    - ``multipart/form-data`` with a ``transcription`` string
    - ``application/json`` with ``{"transcription": "..."}`` (manual mode from frontend)

    We detect content type to decide how to parse the input.
    """
    content_type = request.headers.get("content-type", "")

    # --- JSON body mode (manual transcription from frontend) ---
    if "application/json" in content_type:
        raw = await request.body()
        body_data = json.loads(raw)
        text = body_data.get("transcription", "")
        lang = body_data.get("language", language)
        if text.strip():
            return await _process_text_transcription(text.strip(), lang)

    # --- Form-field transcription mode ---
    if transcription is not None and transcription.strip():
        return await _process_text_transcription(transcription.strip(), language)

    # --- Audio transcription mode (file provided) ---
    if file is not None and file.filename:
        return await _process_audio_transcription(file, language)

    # --- Neither provided ---
    raise ActionExecutionError(
        "Provide either an audio 'file' (multipart) or a 'transcription' text field."
    )


async def _process_text_transcription(text: str, language: str | None) -> TranscribeFlowResponse:
    """Handle a manually typed transcription."""
    _validate_language(language)

    instruction = await resolve_instruction(text)
    result = execute_action(instruction)

    return TranscribeFlowResponse(
        transcription=text,
        instruction=instruction,
        result=_serialize_result(result),
    )


async def _process_audio_transcription(file: UploadFile, language: str | None) -> TranscribeFlowResponse:
    """Handle an uploaded audio file."""
    _validate_audio_file(file)
    lang_code = normalize_transcription_language(language)

    audio_bytes = await file.read()
    if not audio_bytes:
        raise ActionExecutionError("Uploaded audio file is empty.")
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise ActionExecutionError(
            f"Audio file too large ({len(audio_bytes)} bytes). "
            f"Maximum allowed is {MAX_AUDIO_BYTES} bytes."
        )

    filename = file.filename or "audio.webm"
    logger.info(
        "Transcribing %s (%d bytes, language=%s)",
        filename,
        len(audio_bytes),
        lang_code or "auto",
    )

    text = await transcribe_audio(audio_bytes, filename, lang_code)
    logger.info("Transcription result: %s", text)

    instruction = await resolve_instruction(text)
    result = execute_action(instruction)

    return TranscribeFlowResponse(
        transcription=text,
        instruction=instruction,
        result=_serialize_result(result),
    )


def _validate_audio_file(file: UploadFile) -> None:
    if not file.filename:
        raise ActionExecutionError("Uploaded file has no filename.")

    # Check content type if available
    if file.content_type and file.content_type not in ALLOWED_AUDIO_TYPES:
        # Be lenient: just warn, don't reject — browsers may report generic types
        logger.warning(
            "Unexpected audio content type: %s (file: %s)",
            file.content_type,
            file.filename,
        )


def _validate_language(language: str | None) -> None:
    """Light check — actual validation happens in normalize_transcription_language."""
    if language is not None:
        normalize_transcription_language(language)


def _serialize_result(result: Any) -> Any:
    """Convert Pydantic models to dicts for the response."""
    if hasattr(result, "model_dump"):
        return result.model_dump()
    if isinstance(result, list):
        return [item.model_dump() if hasattr(item, "model_dump") else item for item in result]
    return result
