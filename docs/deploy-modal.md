# Deploying the API on Modal

`deploy/modal_app.py` serves the FastAPI app (`counterflow.serve.app`) from a Modal
container that **scales to zero**: `min_containers=0`, so an idle app costs nothing, and the
first request after idling pays a cold start (container start plus checkpoint load). It has
not been deployed from here; these are the steps to do it yourself.

## One-time setup

```sh
uv sync --extra deploy          # installs the modal client
uv run modal setup              # log in
uv run modal volume create counterflow-runs
# a run directory holds tokenizer.json + model.pt, as scripts/train.py writes it
uv run modal volume put counterflow-runs runs/phase2 /phase2
```

The volume is mounted at the parent of `CF_RUN_DIR`: with the default `CF_RUN_DIR=/runs/phase2`,
the volume appears at `/runs` and its `phase2/` folder is the run. To serve another
checkpoint, copy that run to the volume and change `CF_RUN_DIR` (for example
`/runs/phase2-best`). The checkpoint path is the only thing you must set.

## Deploy

```sh
CF_RUN_DIR=/runs/phase2 uv run modal deploy deploy/modal_app.py   # prints the URL
curl -s $URL/healthz
uv run python scripts/make_tiny_run.py /tmp/tiny   # an example request.json (random tiny model)
curl -s -X POST $URL/simulate -H 'content-type: application/json' -d @/tmp/tiny/request.json
```

`modal serve deploy/modal_app.py` runs a temporary dev copy with live reload instead.
Modal's web endpoints are public by default; add an auth layer (a proxy-auth token, or a
check in `create_app`) before sharing the URL.

## Config

Environment variables read when you run `modal deploy`:

| variable | default | meaning |
|---|---|---|
| `CF_RUN_DIR` | `/runs/phase2` | run directory inside the volume |
| `CF_MODAL_VOLUME` | `counterflow-runs` | volume name |
| `CF_MODAL_CPU` | 4 | cores per container |
| `CF_MODAL_MEMORY_MB` | 4096 | memory per container |
| `CF_MODAL_GPU` | none | e.g. `T4`; switches to CUDA torch |
| `CF_MODAL_SCALEDOWN_S` | 120 | idle seconds before a container stops |
| `CF_MODAL_MAX_CONTAINERS` | 2 | cost cap on concurrent containers |

Inside the container the app uses the service settings in `counterflow/serve/config.py`
(`CF_MAX_STREAMS`, `CF_MAX_HORIZON_S`, `CF_MAX_TOKENS`, ...); each container runs one
simulation at a time (`CF_CONCURRENCY=1`), so extra requests queue or go to another container.

## Cost notes

Billing is per second of container time: CPU and memory while a container is up, including
the idle `scaledown` window after the last request. Keep `CF_MODAL_MAX_CONTAINERS` low. Each
`/simulate` is CPU-bound token-by-token sampling, so a long horizon with many streams takes
many seconds; `CF_MAX_TOKENS` and `CF_MAX_HORIZON_S` bound it.

## Tracing

Set `OTEL_EXPORTER_OTLP_ENDPOINT` (and headers, if your collector needs them) in a Modal
Secret, and attach it to the function in `modal_app.py`. See `counterflow/serve/tracing.py`.
