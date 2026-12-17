# Peaches — Offline Voice Command Router

Lightweight, offline-capable voice-to-JSON command router built with FastAPI, `faster-whisper`, `sentence-transformers` (`all-MiniLM-L6-v2`), `spaCy`, and SQLite. Designed to run on a laptop now and port cleanly to a Raspberry Pi 4.

## Architecture

```mermaid
flowchart LR
    UI["Frontend UI<br/>(Mic + Waveform, Text Box,<br/>Editable Form, JSON, History)"]
    WS["Browser Web Speech API<br/>(Fallback)"]
    API["FastAPI Backend"]
    STT["faster-whisper<br/>(tiny/base, int8 CPU)"]
    CLEAN["Text Cleanup<br/>(Wake word 'peaches', fillers)"]
    CLF["Hybrid Classifier<br/>(all-MiniLM-L6-v2 + keyword rules)"]
    THRESH{"Confidence >=<br/>threshold?"}
    UNCLEAR["general_unclear"]
    SLOT["spaCy Slot Extractor<br/>(Matcher + entities)"]
    FILL["3-Source Template Filler<br/>(Spoken -> Defaults -> Context)"]
    DB[("SQLite History DB")]
    CFG[("config/buckets.yaml<br/>config/locations.yaml")]

    UI -->|"Audio / Text"| API
    UI -.->|"Fallback transcript"| WS
    API --> STT --> CLEAN --> CLF --> THRESH
    THRESH -->|"No"| UNCLEAR --> DB
    THRESH -->|"Yes"| SLOT --> FILL --> DB
    CFG --> CLF
    CFG --> FILL
    API -->|"JSON Response"| UI
```

## One-Command Run

```bash
pip install -r requirements.txt && python -m spacy download en_core_web_sm && uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

Then open **http://localhost:8000** in your browser.

## Fixed Buckets

1. `fetch_deliver`: `item`, `variant`, `quantity`, `source`, `destination`, `deadline`, `distance_m`, `priority`
2. `navigate_move`: `destination`, `route_preference`, `speed`, `deadline`
3. `information_query`: `topic`, `target`, `time_scope`
4. `device_control`: `device`, `action`, `value`, `location`
5. `reminder_schedule`: `task`, `time`, `repeat`
6. `communication`: `recipient`, `message`, `channel`
7. `status_monitor`: `what_to_watch`, `threshold`, `action`
8. `general_unclear`: `raw_text`, `best_guess_bucket`, `confidence`

Edit `config/buckets.yaml` and `config/locations.yaml` to customize required/optional fields, defaults, clarification questions, distances, and example sentences without changing code.

## API Endpoints

- `POST /transcribe` — Upload audio (`audio` file) and receive `{text, stt_ms}`
- `POST /classify` — Send JSON `{text, use_llm_fallback}` and receive full command JSON
- `POST /command` — Send `audio` file or `text` (form or JSON) and receive full command JSON
- `GET /history` — Retrieve past commands (`?limit=50&bucket=...`)
- `GET /buckets` — Retrieve bucket definitions and required/optional fields

## Testing & Evaluation

```bash
python tests/evaluate.py
pytest tests/test_api.py -v
```
