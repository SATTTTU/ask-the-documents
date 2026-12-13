"""FastAPI entry point for the "Ask the Documents" service."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from .config import Settings
from .gemini import GeminiClient, GeminiError
from .pipeline import RagService
from .schemas import AskRequest, AskResponse, HealthResponse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = Settings.from_env()
    gemini = GeminiClient(settings)
    service = RagService(settings, gemini)
    app.state.settings = settings
    app.state.gemini = gemini
    app.state.service = service

    if settings.gemini_api_key:
        try:
            await service.ensure_index()
        except Exception:
            logger.warning(
                "Startup indexing failed; it will be retried on the first /ask call",
                exc_info=True,
            )
    else:
        logger.warning(
            "GEMINI_API_KEY is not set. Set it in .env before calling /ask."
        )

    try:
        yield
    finally:
        await gemini.aclose()


app = FastAPI(
    title="Ask the Documents",
    description=(
        "Answers shopper questions from the Tavor Trail Gear help centre, "
        "in English or Hebrew, with sources."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/")
async def root() -> dict[str, str]:
    return {
        "service": "Ask the Documents",
        "docs": "/docs",
        "ask": "POST /ask",
        "health": "/health",
    }


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    service: RagService = app.state.service
    settings: Settings = app.state.settings
    return HealthResponse(
        status="ok" if service.index_ready else "index_not_ready",
        index_ready=service.index_ready,
        documents=len({chunk.document for chunk in service.chunks}),
        chunks=len(service.chunks),
        embedding_model=settings.embedding_model,
        llm_model=settings.llm_model,
    )


@app.post("/ask", response_model=AskResponse)
async def ask(request: AskRequest) -> AskResponse:
    service: RagService = app.state.service
    try:
        return await service.ask(request.question)
    except GeminiError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
