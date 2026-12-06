"""HTTP API and demo page.

    uvicorn --factory themdau.api:create_app

POST /api/restore   {"text": "Hom nay troi dep qua"}  ->  the text with diacritics, word by word
                    {"text": "ko bik nua", "teencode": true}  ->  chat shorthand rewritten first
GET  /healthz       the process is up
GET  /readyz        the model is loaded and answers
GET  /              the demo page

Nothing a user types is logged or stored.
"""

from __future__ import annotations

import json
import os
import time
from collections import defaultdict, deque
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from themdau import __version__
from themdau.restorer import Restorer, load

STATIC = Path(__file__).parent / "static"
DEFAULT_MODELS = Path(__file__).resolve().parents[2] / "models"
MAX_CHARACTERS = 5_000


class RestoreIn(BaseModel):
    text: str = Field(max_length=MAX_CHARACTERS)
    teencode: bool = Field(True, description="Rewrite chat shorthand such as 'ko' or 'dc' first")


class PieceOut(BaseModel):
    original: str
    restored: str
    is_word: bool
    confidence: float | None
    alternatives: list[tuple[str, float]]
    teencode: bool


class RestoreOut(BaseModel):
    text: str
    pieces: list[PieceOut]
    milliseconds: float
    model: str


class RateLimiter:
    """Sliding window per client address; enough for one instance (several would share Redis)."""

    def __init__(self, limit: int, seconds: float = 60.0) -> None:
        self.limit, self.seconds = limit, seconds
        self.hits: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        hits = self.hits[key]
        while hits and now - hits[0] > self.seconds:
            hits.popleft()
        if len(hits) >= self.limit:
            return False
        hits.append(now)
        return True


SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self'; style-src 'self'; font-src 'self'; img-src 'self' data:; "
        "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
    "Cross-Origin-Opener-Policy": "same-origin",
}


def create_app(restorer: Restorer | None = None, rate_limit: int | None = None) -> FastAPI:
    models = Path(os.environ.get("THEMDAU_MODELS", DEFAULT_MODELS))
    threads = int(os.environ.get("THEMDAU_THREADS", "1"))
    limiter = RateLimiter(rate_limit or int(os.environ.get("THEMDAU_RATE_LIMIT", "120")))
    state: dict[str, Restorer] = {}

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        state["restorer"] = restorer or load(models, threads)
        state["restorer"].restore("khoi dong")  # warm up before the first real request
        yield

    app = FastAPI(
        title="ThemDau", version=__version__, lifespan=lifespan, docs_url="/api/docs", redoc_url=None
    )

    @app.middleware("http")
    async def headers(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        response = await call_next(request)
        for name, value in SECURITY_HEADERS.items():
            response.headers.setdefault(name, value)
        return response

    @app.post("/api/restore")
    def restore(body: RestoreIn, request: Request) -> RestoreOut:
        client = request.client.host if request.client else "unknown"
        if not limiter.allow(client):
            raise HTTPException(429, "Too many requests; try again in a minute.")
        started = time.perf_counter()
        result = state["restorer"].restore(body.text, teencode=body.teencode)
        return RestoreOut(
            text=result.text,
            pieces=[PieceOut(**vars(p)) for p in result.pieces],
            milliseconds=round((time.perf_counter() - started) * 1000, 2),
            model=f"themdau-bilstm-int8+bigram {__version__}",
        )

    @app.get("/api/model")
    def model_info() -> JSONResponse:
        """Size, version and test results of the model being served (written by train/evaluate.py)."""
        card = models / "model.json"
        data = json.loads(card.read_text(encoding="utf-8")) if card.exists() else {}
        return JSONResponse({"version": __version__, **data})

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz() -> JSONResponse:
        ready = "restorer" in state and bool(state["restorer"].restore("san sang").text)
        return JSONResponse({"status": "ready" if ready else "loading"}, status_code=200 if ready else 503)

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app
