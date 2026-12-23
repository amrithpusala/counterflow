"""A tiny randomly initialized run directory and a matching example /simulate request, for
smoke tests of the API, the Docker image and the Modal app (no real data, no training).

uv run python scripts/make_tiny_run.py /tmp/tiny-run
# -> /tmp/tiny-run/{tokenizer.json, model.pt, request.json}
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "tests"))

from synth import random_stream

from counterflow.book import book_at, replay
from counterflow.model import EventGPT, config_for
from counterflow.tokenizer import Tokenizer


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/tiny")
    out.mkdir(parents=True, exist_ok=True)
    import torch

    ev = random_stream(n_msgs=200, seed=6)
    f = replay(ev).frame
    tok = Tokenizer.fit(f, "touch_dt")
    torch.manual_seed(0)
    m = EventGPT(config_for(tok.layout, ctx=60, d_model=32, n_layers=1, n_heads=2, d_ff=64))
    tok.save(out / "tokenizer.json")
    torch.save({"config": m.c.to_dict(), "state": m.state_dict(), "step": 0,
                "val_loss": float("nan")}, out / "model.pt")
    ts = int(f["ts_ns"][-1])
    b = book_at(ev, ts + 1)
    req = {"book": {"ts_ns": ts,
                    "bids": [{"price": int(p), "size": int(s)} for p, s in b.sides[0].items()],
                    "asks": [{"price": int(p), "size": int(s)} for p, s in b.sides[1].items()]},
           "horizon_s": 2.0, "n_streams": 4, "seed": 0,
           "order": {"side": "buy", "size": 5 * 10**7, "delay_ms": 500},
           "impact_horizons_s": [0.1, 0.5, 1.0]}
    (out / "request.json").write_text(json.dumps(req))
    print(f"wrote {out}/tokenizer.json, model.pt ({m.n_params():,} params), request.json")


if __name__ == "__main__":
    main()
