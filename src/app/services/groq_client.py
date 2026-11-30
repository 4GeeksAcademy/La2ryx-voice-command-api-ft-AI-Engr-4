"""Groq API client for transcription and LLM-based instruction routing."""

import json
import logging
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from groq import AsyncGroq
from httpx import Timeout

from src.app.core.config import get_settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Structured system prompt with few-shot examples
# ---------------------------------------------------------------------------

_INSTRUCTION_SYSTEM_PROMPT = """You are a task-management routing assistant. Analyse a user's spoken or typed command and decide which API endpoint it maps to.

Return **only** a JSON object in this exact shape:
{"endpoint": "<path>", "method": "<HTTP_VERB>", "params": {...}}

Available endpoints:

1. **List all tasks** — `GET /tasks`
   - Params: (none)
   - "show my tasks" → {"endpoint": "/tasks", "method": "GET", "params": {}}

2. **Create a new task** — `POST /tasks`
   - Params: {"title": "<task title>"}
   - "add buy groceries" → {"endpoint": "/tasks", "method": "POST", "params": {"title": "Buy groceries"}}

3. **Replace a task entirely** — `PUT /tasks/{task_id}`
   - Params: {"task_id": <int>, "title": "<new title>", "done": <bool>}
   - "replace task 1 with read a book done" → {"endpoint": "/tasks", "method": "PUT", "params": {"task_id": 1, "title": "Read a book", "done": true}}

4. **Partially update a task** — `PATCH /tasks/{task_id}`
   - Params: one or both of {"task_id": <int>, "title": "<new title>", "done": <bool>}
   - "mark task 1 as done" → {"endpoint": "/tasks", "method": "PATCH", "params": {"task_id": 1, "done": true}}
   - "rename task 2 to walk the dog" → {"endpoint": "/tasks", "method": "PATCH", "params": {"task_id": 2, "title": "Walk the dog"}}

5. **Delete a task** — `DELETE /tasks/{task_id}`
   - Params: {"task_id": <int>}
   - "remove task 3" → {"endpoint": "/tasks", "method": "DELETE", "params": {"task_id": 3}}

Rules:
- Return ONLY the JSON object — no markdown, no backticks, no explanation.
- If ambiguous, pick the most likely intent.
- When unsure about a title, extract the most meaningful phrase.
- Never use hardcoded keyword matching; understand the semantic intent."""  # noqa: E501


# ---------------------------------------------------------------------------
# LLM routing
# ---------------------------------------------------------------------------


async def _get_groq_client() -> AsyncGroq:
    settings = get_settings()
    return AsyncGroq(
        api_key=settings.groq_api_key,
        http_client=None,
        timeout=Timeout(settings.request_timeout_seconds),
    )


async def route_instruction(transcription: str) -> dict[str, Any]:
    """Send the transcription to an LLM and return the routing JSON.

    Returns a dict with keys ``endpoint``, ``method``, ``params``.
    Raises ``InstructionRoutingError`` on failure.
    """
    settings = get_settings()
    client = await _get_groq_client()

    response = await client.chat.completions.create(
        model=settings.groq_model,
        messages=[
            {"role": "system", "content": _INSTRUCTION_SYSTEM_PROMPT},
            {"role": "user", "content": transcription},
        ],
        response_format={"type": "json_object"},
        temperature=0.1,
    )

    raw = response.choices[0].message.content
    if not raw:
        raise InstructionRoutingError("LLM returned an empty response")

    return _parse_llm_json(raw)


def _parse_llm_json(raw: str) -> dict[str, Any]:
    """Parse and validate the LLM JSON response. Retries once on malformed JSON."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        # Attempt to extract JSON from markdown fences
        import re

        match = re.search(r"```(?:json)?\s*([\s\S]*?)```", raw)
        if match:
            try:
                data = json.loads(match.group(1))
            except json.JSONDecodeError:
                raise InstructionRoutingError(
                    f"LLM returned invalid JSON even after extraction: {raw[:300]}"
                )
        else:
            raise InstructionRoutingError(
                f"LLM returned invalid JSON: {raw[:300]}"
            )

    if not isinstance(data, dict):
        raise InstructionRoutingError(f"LLM response is not a JSON object: {data}")

    endpoint = data.get("endpoint")
    method = data.get("method")
    params = data.get("params", {})

    if not isinstance(endpoint, str) or not endpoint:
        raise InstructionRoutingError(f"Missing or invalid 'endpoint' in LLM response: {data}")
    if not isinstance(method, str) or not method:
        raise InstructionRoutingError(f"Missing or invalid 'method' in LLM response: {data}")
    if not isinstance(params, dict):
        params = {}

    return {
        "endpoint": endpoint,
        "method": method.upper(),
        "params": params,
    }


class InstructionRoutingError(Exception):
    """Raised when the LLM cannot produce valid routing JSON."""


# ---------------------------------------------------------------------------
# Transcription
# ---------------------------------------------------------------------------


async def transcribe_audio(audio_data: bytes, filename: str, language: str | None = None) -> str:
    """Transcribe audio bytes to text using Groq Whisper."""
    settings = get_settings()
    client = await _get_groq_client()

    content_type = _infer_mime_type(filename)

    # Convert problematic formats (WebM/Opus) to WAV for better Groq compatibility
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext in ("webm", "ogg"):
        logger.info("Converting %s to WAV for Groq compatibility", filename)
        audio_data, filename, content_type = _convert_to_wav(audio_data, filename)

    params: dict[str, Any] = {
        "model": settings.groq_transcription_model,
    }
    if language:
        params["language"] = language

    try:
        response = await client.audio.transcriptions.create(
            **params,  # type: ignore[arg-type]
            file=(filename, audio_data, content_type),  # type: ignore[arg-type]
        )
    except Exception as exc:
        raise TranscriptionError(
            f"Groq could not process the audio file: {exc}"
        ) from exc

    text = getattr(response, "text", None) or ""
    text = text.strip()
    if not text:
        raise TranscriptionError("Whisper returned an empty transcription")
    return text


def _convert_to_wav(audio_data: bytes, original_filename: str) -> tuple[bytes, str, str]:
    """Convert audio bytes to 16-bit 16 kHz mono WAV using ffmpeg.

    Returns ``(wav_bytes, wav_filename, wav_mime)``.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = Path(tmpdir) / original_filename
        out_path = Path(tmpdir) / "converted.wav"
        in_path.write_bytes(audio_data)

        result = subprocess.run(
            [
                "ffmpeg",
                "-y",                     # overwrite output
                "-i", str(in_path),       # input file
                "-ar", "16000",           # 16 kHz sample rate
                "-ac", "1",               # mono
                "-sample_fmt", "s16",     # 16-bit signed PCM
                "-vn",                    # drop any video track
                str(out_path),
            ],
            capture_output=True,
            timeout=60,
        )
        if result.returncode != 0:
            logger.warning(
                "ffmpeg conversion failed (stderr): %s",
                result.stderr.decode(errors="replace")[:500],
            )
            # Return original data if conversion fails
            return audio_data, original_filename, _infer_mime_type(original_filename)

        wav_bytes = out_path.read_bytes()
        logger.info(
            "Converted %d bytes %s -> %d bytes WAV",
            len(audio_data),
            original_filename,
            len(wav_bytes),
        )
        return wav_bytes, "command.wav", "audio/wav"


def _infer_mime_type(filename: str) -> str:
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    mime_map = {
        "webm": "audio/webm",
        "mp4": "audio/mp4",
        "m4a": "audio/mp4",
        "ogg": "audio/ogg",
        "wav": "audio/wav",
        "mp3": "audio/mpeg",
        "flac": "audio/flac",
    }
    return mime_map.get(ext, "application/octet-stream")


class TranscriptionError(Exception):
    """Raised when audio transcription fails."""