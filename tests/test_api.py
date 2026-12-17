import io
import wave
from pathlib import Path
import sys

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.main import app


def _make_silent_wav(duration_s: float = 0.5, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * int(duration_s * sample_rate))
    return buf.getvalue()


def test_endpoints_end_to_end():
    with TestClient(app) as client:
        # 1. Health & Buckets
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

        r = client.get("/buckets")
        assert r.status_code == 200
        buckets = r.json()["buckets"]
        assert len(buckets) == 8
        assert "fetch_deliver" in buckets
        assert "general_unclear" in buckets

        # 2. Classify example from spec: "Peaches, get me some water"
        r = client.post("/classify", json={"text": "Peaches, get me some water"})
        assert r.status_code == 200
        data = r.json()
        assert data["raw_text"] == "get me some water"
        assert data["wake_word"] == "peaches"
        assert data["bucket"] == "fetch_deliver"
        assert data["template"]["item"] == "water"
        assert data["template"]["destination"] == "speaker_location"
        assert data["template"]["quantity"] == 1
        assert "variant" in data["missing_required"]
        assert data["clarification_question"] == "RO or normal water?"

        # 3. Short input rejected cleanly
        r = client.post("/classify", json={"text": "a"})
        assert r.status_code == 400

        # 4. /command with text JSON
        r = client.post("/command", json={"text": "Peaches, turn on the bedroom lights"})
        assert r.status_code == 200
        assert r.json()["bucket"] == "device_control"

        # 5. /transcribe empty audio -> 400
        r = client.post(
            "/transcribe",
            files={"audio": ("empty.wav", b"123", "audio/wav")},
        )
        assert r.status_code == 400

        # 6. /transcribe silent wav -> 400 (no speech detected)
        silent_wav = _make_silent_wav(0.5)
        r = client.post(
            "/transcribe",
            files={"audio": ("silent.wav", silent_wav, "audio/wav")},
        )
        assert r.status_code == 400

        # 7. /history returns saved commands
        r = client.get("/history?limit=10")
        assert r.status_code == 200
        assert r.json()["count"] >= 2
