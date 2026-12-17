from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.api.routes import router
from backend.buckets.filler import NLPPipeline
from backend.db.sqlite_store import SQLiteStore
from backend.stt.whisper_stt import WhisperSTT


@asynccontextmanager
async def lifespan(app: FastAPI):
    root = Path(__file__).resolve().parents[1]
    app.state.pipeline = NLPPipeline(root / "config")
    app.state.stt = WhisperSTT()
    app.state.store = SQLiteStore(root / "peaches_history.db")
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="Peaches Voice Command Router",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)

    frontend_dir = Path(__file__).resolve().parents[1] / "frontend"
    if frontend_dir.exists():
        app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")

    return app


app = create_app()
