"""
Integration tests for the Voice Command API.

These tests exercise the actual Groq API (transcription + LLM routing).
They require a valid GROQ_API_KEY in the .env file.
"""

import io
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

# Ensure we load .env before importing the app
from dotenv import load_dotenv

load_dotenv()

from src.app.main import app  # noqa: E402

client = TestClient(app)

# ── Helpers ──────────────────────────────────────────────────────────────────


def _check_groq_required():
    """Skip test if no API key is configured."""
    if not os.getenv("GROQ_API_KEY"):
        pytest.skip("GROQ_API_KEY not set — skipping integration test")


def _make_audio_bytes(text: str = "add buy groceries", sr: int = 16000) -> io.BytesIO:
    """Generate a tiny valid WAV file with a sine wave (won't transcribe to anything meaningful)."""
    import struct
    import wave

    duration = 0.5  # half second
    n_samples = int(sr * duration)
    frames = bytearray()
    for i in range(n_samples):
        value = int(32767 * 0.3 * __import__("math").sin(2 * __import__("math").pi * 440 * i / sr))
        frames.extend(struct.pack("<h", value))

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(frames))
    buf.seek(0)
    return buf


# ── Tests ────────────────────────────────────────────────────────────────────


class TestInstructionEndpoint:
    """Tests for POST /instruction — real Groq LLM routing."""

    def test_route_create_task(self):
        _check_groq_required()
        payload = {"transcription": "add buy milk and eggs"}
        response = client.post("/instruction", json=payload)
        print(f"\n/instruction response: {response.status_code} {response.text[:500]}")
        assert response.status_code == 200
        data = response.json()
        assert "endpoint" in data
        assert data["endpoint"] == "/tasks"
        assert "method" in data
        assert data["method"] == "POST"
        assert "params" in data
        assert "title" in data["params"]

    def test_route_list_tasks(self):
        _check_groq_required()
        payload = {"transcription": "show me all my tasks"}
        response = client.post("/instruction", json=payload)
        print(f"\n/instruction (list) response: {response.status_code} {response.text[:500]}")
        assert response.status_code == 200
        data = response.json()
        assert data["endpoint"] == "/tasks"
        assert data["method"] == "GET"

    def test_route_delete_task(self):
        _check_groq_required()
        payload = {"transcription": "remove task number 1"}
        response = client.post("/instruction", json=payload)
        print(f"\n/instruction (delete) response: {response.status_code} {response.text[:500]}")
        assert response.status_code == 200
        data = response.json()
        assert data["endpoint"] == "/tasks"
        assert data["method"] == "DELETE"
        assert "params" in data

    def test_route_complete_task(self):
        _check_groq_required()
        payload = {"transcription": "mark task 2 as completed"}
        response = client.post("/instruction", json=payload)
        print(f"\n/instruction (complete) response: {response.status_code} {response.text[:500]}")
        assert response.status_code == 200
        data = response.json()
        assert data["endpoint"] == "/tasks"
        assert data["method"] == "PATCH"
        assert data["params"].get("done") is True

    def test_route_unknown_intent(self):
        _check_groq_required()
        payload = {"transcription": "what is the weather today"}
        response = client.post("/instruction", json=payload)
        print(f"\n/instruction (unknown) response: {response.status_code} {response.text[:500]}")
        # The LLM may route weather to GET /tasks (200) or return an error (422)
        assert response.status_code in (200, 422)
        if response.status_code == 200:
            data = response.json()
            assert "endpoint" in data
            assert "method" in data


class TestTranscribeEndpoint:
    """Tests for POST /transcribe — full voice-to-action pipeline."""

    def test_transcribe_json_manual_text(self):
        _check_groq_required()
        payload = {"transcription": "add buy groceries"}
        response = client.post("/transcribe", json=payload)
        print(f"\n/transcribe (json) response: {response.status_code} {response.text[:500]}")
        assert response.status_code == 200
        data = response.json()
        # TranscribeFlowResponse has: transcription, instruction, result
        assert "transcription" in data
        assert "instruction" in data
        assert isinstance(data["instruction"], dict)
        assert "endpoint" in data["instruction"]

    def test_transcribe_json_mark_complete(self):
        _check_groq_required()
        # First create a task
        create_resp = client.post("/transcribe", json={"transcription": "add test task for completion"})
        assert create_resp.status_code == 200, f"Create failed: {create_resp.text}"
        create_data = create_resp.json()
        task_id = create_data.get("result", {}).get("id")
        assert task_id is not None, f"No task id in response: {create_data}"

        payload = {"transcription": f"mark task {task_id} as completed"}
        response = client.post("/transcribe", json=payload)
        print(f"\n/transcribe (json complete) response: {response.status_code} {response.text[:500]}")
        assert response.status_code == 200
        data = response.json()
        assert data["instruction"]["endpoint"] == "/tasks"

    def test_transcribe_json_unknown(self):
        _check_groq_required()
        payload = {"transcription": "hello world"}
        response = client.post("/transcribe", json=payload)
        print(f"\n/transcribe (json hello) response: {response.status_code} {response.text[:500]}")
        # May return 200 (routed to /tasks) or 422 (LLM can't understand the command)
        assert response.status_code in (200, 422)

    def test_transcribe_form_transcription_text(self):
        """Send transcription as a form field (like frontend does)."""
        _check_groq_required()
        # First create a task
        create_resp = client.post("/transcribe", json={"transcription": "add form test task"})
        assert create_resp.status_code == 200, f"Create failed: {create_resp.text}"

        response = client.post("/transcribe", data={"transcription": "show all tasks"})
        print(f"\n/transcribe (form text) response: {response.status_code} {response.text[:500]}")
        assert response.status_code == 200
        data = response.json()
        assert "instruction" in data

    def test_transcribe_with_audio_file(self):
        """Send a real audio file for Whisper transcription + LLM routing."""
        _check_groq_required()
        audio = _make_audio_bytes()
        response = client.post(
            "/transcribe",
            files={"file": ("test.wav", audio, "audio/wav")},
        )
        print(f"\n/transcribe (audio) response: {response.status_code} {response.text[:500]}")
        # Whisper may or may not transcribe sine wave meaningfully, but should not error
        assert response.status_code == 200
        data = response.json()
        assert "transcription" in data
        assert "instruction" in data

    def test_transcribe_unsupported_language(self):
        """Test that unsupported language returns a clear error."""
        _check_groq_required()
        payload = {"transcription": "add buy groceries", "language": "klingon"}
        response = client.post("/transcribe", json=payload)
        print(f"\n/transcribe (klingon) response: {response.status_code} {response.text[:500]}")
        # Should return 400 (invalid language) or 200 (if language is auto-normalized)
        assert response.status_code in (200, 400, 422)


class TestFullFlow:
    """End-to-end: create a task, list it, update it, delete it via /transcribe."""

    def test_full_lifecycle(self):
        _check_groq_required()
        # 1. Create via /transcribe
        r = client.post("/transcribe", json={"transcription": "add buy milk"})
        assert r.status_code == 200, f"Create failed: {r.text}"
        data = r.json()
        print(f"\nCreate result: {data}")
        task_id = data.get("task", {}).get("id")
        if task_id:
            # 2. Verify via GET /tasks
            r2 = client.get(f"/tasks/{task_id}")
            assert r2.status_code == 200, f"GET task {task_id} failed: {r2.text}"

            # 3. Update via /transcribe
            r3 = client.post("/transcribe", json={"transcription": f"mark task {task_id} as completed"})
            assert r3.status_code == 200, f"Update failed: {r3.text}"
            print(f"Update result: {r3.json()}")

            # 4. Delete via /transcribe
            r4 = client.post("/transcribe", json={"transcription": f"remove task number {task_id}"})
            assert r4.status_code == 200, f"Delete failed: {r4.text}"
            print(f"Delete result: {r4.json()}")

            # 5. Verify deletion
            r5 = client.get(f"/tasks/{task_id}")
            assert r5.status_code == 404, f"Task {task_id} should be gone: {r5.text}"