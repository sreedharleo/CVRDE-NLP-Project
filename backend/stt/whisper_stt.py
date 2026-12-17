import os
import tempfile
import time
from pathlib import Path
from typing import Optional, Tuple

from faster_whisper import WhisperModel


class AudioValidationError(ValueError):
    """Raised when uploaded audio is empty, too short, or invalid."""


class WhisperSTT:
    """Lightweight CPU faster-whisper wrapper (tiny/base int8) for laptop & Pi 4."""

    def __init__(
        self,
        model_size: Optional[str] = None,
        device: str = "cpu",
        compute_type: str = "int8",
    ) -> None:
        self.model_size = model_size or os.getenv("WHISPER_MODEL", "tiny")
        self.device = device
        self.compute_type = compute_type
        self._model: Optional[WhisperModel] = None

    def _get_model(self) -> WhisperModel:
        if self._model is None:
            self._model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
            )
        return self._model

    def transcribe_bytes(
        self,
        audio_bytes: bytes,
        filename: str = "audio.webm",
        language: str = "en",
    ) -> Tuple[str, float]:
        if not audio_bytes or len(audio_bytes) < 800:
            raise AudioValidationError("Audio is empty or too short to transcribe.")

        suffix = Path(filename).suffix or ".webm"
        t0 = time.perf_counter()

        tmp_path: Optional[str] = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(audio_bytes)
                tmp_path = tmp.name

            model = self._get_model()
            segments, info = model.transcribe(
                tmp_path,
                language=language,
                beam_size=1,
                vad_filter=True,
            )
            if getattr(info, "duration", 1.0) < 0.25:
                raise AudioValidationError("Audio duration is too short (< 0.25s).")

            text = " ".join(seg.text.strip() for seg in segments).strip()
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            if not text:
                raise AudioValidationError("No speech detected in audio.")
            return text, elapsed_ms
        except AudioValidationError:
            raise
        except Exception as exc:
            raise AudioValidationError(f"Could not decode audio: {exc}") from exc
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
