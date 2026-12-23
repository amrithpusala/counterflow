"""Service settings, read from the environment once at startup."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    run_dir: Path | None  # CF_RUN_DIR: a training run (tokenizer.json + model.pt)
    device: str = "cpu"  # CF_DEVICE: cpu or cuda. MPS is refused (see below)
    max_streams: int = 64  # CF_MAX_STREAMS: per request
    max_horizon_s: float = 600.0  # CF_MAX_HORIZON_S
    max_grid_points: int = 20_000  # CF_MAX_GRID_POINTS: horizon / grid step
    max_tokens: int = 5_000_000  # CF_MAX_TOKENS: sampling steps per request
    max_events_out: int = 50_000  # CF_MAX_EVENTS_OUT: per stream, when events are requested
    concurrency: int = 1  # CF_CONCURRENCY: simulations at once in this process
    torch_threads: int = 0  # CF_TORCH_THREADS: 0 = torch's default

    @classmethod
    def from_env(cls) -> Settings:
        e = os.environ
        run = e.get("CF_RUN_DIR")
        return cls(
            run_dir=Path(run) if run else None,
            device=e.get("CF_DEVICE", "cpu"),
            max_streams=int(e.get("CF_MAX_STREAMS", 64)),
            max_horizon_s=float(e.get("CF_MAX_HORIZON_S", 600)),
            max_grid_points=int(e.get("CF_MAX_GRID_POINTS", 20_000)),
            max_tokens=int(e.get("CF_MAX_TOKENS", 5_000_000)),
            max_events_out=int(e.get("CF_MAX_EVENTS_OUT", 50_000)),
            concurrency=int(e.get("CF_CONCURRENCY", 1)),
            torch_threads=int(e.get("CF_TORCH_THREADS", 0)),
        )


def check_device(device: str) -> str:
    """cpu or cuda[:n]. MPS is refused: on a Mac, the GPU is kept for training runs, and the
    service is meant for CPU containers or CUDA hosts."""
    if device == "cpu" or device == "cuda" or device.startswith("cuda:"):
        return device
    raise ValueError(f"CF_DEVICE must be cpu or cuda, not {device!r}")
