from typing import Any, Dict, Optional

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile

from backend.models import ClassifyRequest, CommandResponse
from backend.stt.whisper_stt import AudioValidationError

router = APIRouter()


@router.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@router.get("/buckets")
def get_buckets(request: Request) -> Dict[str, Any]:
    pipeline = request.app.state.pipeline
    buckets_out = {}
    for name, cfg in pipeline.config.buckets.items():
        buckets_out[name] = {
            "description": cfg.get("description", ""),
            "required_fields": cfg.get("required_fields", []),
            "optional_fields": cfg.get("optional_fields", []),
            "defaults": cfg.get("defaults", {}),
        }
    return {
        "wake_word": pipeline.wake_word,
        "confidence_threshold": pipeline.classifier.confidence_threshold,
        "buckets": buckets_out,
    }


@router.get("/history")
def get_history(
    request: Request,
    limit: int = 50,
    bucket: Optional[str] = None,
) -> Dict[str, Any]:
    store = request.app.state.store
    items = store.get_history(limit=min(max(limit, 1), 200), bucket=bucket)
    return {"count": len(items), "items": items}


@router.post("/transcribe")
async def transcribe_audio(
    request: Request,
    audio: UploadFile = File(...),
) -> Dict[str, Any]:
    stt = request.app.state.stt
    audio_bytes = await audio.read()
    try:
        text, stt_ms = stt.transcribe_bytes(audio_bytes, filename=audio.filename or "audio.webm")
    except AudioValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"text": text, "stt_ms": stt_ms}


@router.post("/classify", response_model=CommandResponse)
def classify_text(request: Request, body: ClassifyRequest) -> CommandResponse:
    cleaned_input = body.text.strip()
    if len(cleaned_input) < 2:
        raise HTTPException(status_code=400, detail="Input text is too short.")

    pipeline = request.app.state.pipeline
    store = request.app.state.store

    result = pipeline.process_text(
        cleaned_input,
        stt_ms=0.0,
        use_llm_fallback=body.use_llm_fallback,
    )
    store.save_command(result.model_dump(), input_mode="text")
    return result


@router.post("/command", response_model=CommandResponse)
async def process_command(
    request: Request,
    audio: Optional[UploadFile] = File(default=None),
    text: Optional[str] = Form(default=None),
    use_llm_fallback: Optional[bool] = Form(default=None),
) -> CommandResponse:
    pipeline = request.app.state.pipeline
    stt = request.app.state.stt
    store = request.app.state.store

    content_type = request.headers.get("content-type", "")
    if "application/json" in content_type:
        payload = await request.json()
        text = payload.get("text")
        use_llm_fallback = payload.get("use_llm_fallback")

    stt_ms = 0.0
    input_mode = "text"
    transcript = (text or "").strip()

    if audio is not None:
        input_mode = "voice"
        audio_bytes = await audio.read()
        try:
            transcript, stt_ms = stt.transcribe_bytes(
                audio_bytes, filename=audio.filename or "audio.webm"
            )
        except AudioValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not transcript or len(transcript) < 2:
        raise HTTPException(status_code=400, detail="Provide either non-empty text or valid audio.")

    result = pipeline.process_text(
        transcript,
        stt_ms=stt_ms,
        use_llm_fallback=use_llm_fallback,
    )
    store.save_command(result.model_dump(), input_mode=input_mode)
    return result
