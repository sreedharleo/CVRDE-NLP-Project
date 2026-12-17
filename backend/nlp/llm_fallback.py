import json
import os
import urllib.request
from typing import Any, Dict, Optional


def try_local_llm_fallback(
    text: str,
    bucket: str,
    schema: Dict[str, Any],
    enabled: bool = False,
    endpoint: Optional[str] = None,
    model: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    Optional local small-LLM fallback (off by default).
    Calls an Ollama-compatible local endpoint with JSON schema constraints.
    """
    if not enabled:
        return None

    url = endpoint or os.getenv("LOCAL_LLM_URL", "http://localhost:11434/api/generate")
    llm_model = model or os.getenv("LOCAL_LLM_MODEL", "qwen2.5:1.5b")

    prompt = (
        f"Extract slots for bucket '{bucket}' from the voice command.\n"
        f"Command: {text}\n"
        f"Return ONLY valid JSON matching this schema: {json.dumps(schema)}"
    )
    payload = json.dumps({
        "model": llm_model,
        "prompt": prompt,
        "format": schema,
        "stream": False,
    }).encode("utf-8")

    try:
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=4) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            raw_json = body.get("response", "{}")
            return json.loads(raw_json)
    except Exception:
        return None
