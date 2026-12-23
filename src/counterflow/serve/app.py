"""The HTTP API.

    CF_RUN_DIR=runs/phase2 uv run uvicorn counterflow.serve.app:app --port 8000

POST /simulate   counterfactual simulation, see counterflow.serve.schemas
GET  /model      what is loaded
GET  /healthz    liveness (200 once the model is loaded)
"""

from __future__ import annotations

import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, HTTPException, Request
from opentelemetry.sdk.trace import SpanProcessor

from counterflow.serve.config import Settings
from counterflow.serve.schemas import SimulateRequest, SimulateResponse
from counterflow.serve.service import RequestError, simulate
from counterflow.serve.store import LoadedModel, load_run
from counterflow.serve.tracing import instrument, make_provider


def create_app(settings: Settings | None = None, model: LoadedModel | None = None,
               span_processors: list[SpanProcessor] | None = None) -> FastAPI:
    """settings default to the environment. Pass `model` to skip loading CF_RUN_DIR (tests)."""
    st = settings or Settings.from_env()
    provider = make_provider(span_processors)
    tracer = provider.get_tracer("counterflow.serve")
    slots = threading.BoundedSemaphore(max(st.concurrency, 1))

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if st.torch_threads > 0:
            torch.set_num_threads(st.torch_threads)
        if model is not None:
            app.state.model = model
        elif st.run_dir is not None:
            with tracer.start_as_current_span("load_model"):
                app.state.model = load_run(st.run_dir, st.device)
        else:
            raise RuntimeError("set CF_RUN_DIR to a run directory (tokenizer.json + model.pt)")
        yield
        provider.shutdown()

    app = FastAPI(title="counterflow", version="0.1.0", lifespan=lifespan,
                  description="Counterfactual L2 order book simulation with EventGPT")
    instrument(app, provider)

    def loaded(request: Request) -> LoadedModel:
        m = getattr(request.app.state, "model", None)
        if m is None:
            raise HTTPException(503, "model not loaded")
        return m

    @app.get("/healthz")
    def healthz(request: Request) -> dict[str, str]:
        loaded(request)
        return {"status": "ok"}

    @app.get("/model")
    def model_info(request: Request) -> dict[str, object]:
        return loaded(request).info()

    @app.post("/simulate", response_model=SimulateResponse)
    def simulate_route(req: SimulateRequest, request: Request) -> SimulateResponse:
        # sync route: FastAPI runs it in a worker thread; the semaphore keeps CPU-bound
        # generations from oversubscribing the cores
        lm = loaded(request)
        with slots:
            try:
                return simulate(req, lm, st, tracer)
            except RequestError as e:
                raise HTTPException(422, str(e)) from e

    return app


def __getattr__(name: str) -> FastAPI:
    """`counterflow.serve.app:app` for uvicorn, built on first access (not on import)."""
    if name == "app":
        a = create_app()
        globals()["app"] = a
        return a
    raise AttributeError(name)
