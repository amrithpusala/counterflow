"""Modal deployment of the simulation API. Scales to zero; the checkpoint path is config.

Nothing here runs on import except building the app object, so `import` is safe without a
Modal account. Deploy it yourself, see docs/deploy-modal.md:

    modal deploy deploy/modal_app.py

Config (environment variables read at deploy time, then baked into the container):
    CF_MODAL_VOLUME      Modal Volume holding runs                  (default: counterflow-runs)
    CF_RUN_DIR           run directory INSIDE the volume mount      (default: /runs/phase2)
    CF_MODAL_CPU         CPU cores per container                    (default: 4)
    CF_MODAL_MEMORY_MB   memory per container                       (default: 4096)
    CF_MODAL_GPU         optional GPU type, e.g. "T4"; empty = CPU  (default: none)
                         (a GPU also switches the image to PyPI's CUDA torch)
    CF_MODAL_SCALEDOWN_S idle seconds before a container stops      (default: 120)
    CF_MODAL_MAX_CONTAINERS  upper bound on containers (cost cap)   (default: 2)
min_containers is 0, so an idle app costs nothing; the first request after idling pays a
cold start (image start + checkpoint load).
"""

from __future__ import annotations

import os
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
RUN_DIR = os.environ.get("CF_RUN_DIR", "/runs/phase2")
VOLUME = os.environ.get("CF_MODAL_VOLUME", "counterflow-runs")
GPU = os.environ.get("CF_MODAL_GPU") or None

_base = modal.Image.debian_slim(python_version="3.12")
if not GPU:  # pyproject pins the CPU wheel index only for `uv sync`; do the same here, so
    # pip does not pull the ~2 GB CUDA build of torch from PyPI
    _base = _base.pip_install("torch", index_url="https://download.pytorch.org/whl/cpu")
image = (
    _base.pip_install_from_pyproject(str(ROOT / "pyproject.toml"))  # runtime dependencies
    .env({"CF_RUN_DIR": RUN_DIR, "CF_DEVICE": "cuda" if GPU else "cpu",
          "CF_CONCURRENCY": "1", "PYTHONUNBUFFERED": "1",
          "OTEL_SERVICE_NAME": os.environ.get("OTEL_SERVICE_NAME", "counterflow")})
    .add_local_python_source("counterflow")
)

app = modal.App("counterflow", image=image)
runs = modal.Volume.from_name(VOLUME, create_if_missing=False)


@app.function(
    volumes={str(Path(RUN_DIR).parent): runs},
    cpu=float(os.environ.get("CF_MODAL_CPU", 4)),
    memory=int(os.environ.get("CF_MODAL_MEMORY_MB", 4096)),
    gpu=GPU,
    min_containers=0,
    max_containers=int(os.environ.get("CF_MODAL_MAX_CONTAINERS", 2)),
    scaledown_window=int(os.environ.get("CF_MODAL_SCALEDOWN_S", 120)),
    timeout=900,
)
@modal.concurrent(max_inputs=4)
@modal.asgi_app()
def api():  # type: ignore[no-untyped-def]
    from counterflow.serve.app import create_app

    return create_app()
