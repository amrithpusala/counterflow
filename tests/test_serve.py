from collections.abc import Iterator
from pathlib import Path

import polars as pl
import pytest
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from tiny import Tiny, save_run, tiny

from counterflow.book import book_at, replay
from counterflow.serve.app import create_app
from counterflow.serve.config import Settings, check_device
from counterflow.serve.store import load_run

SEC = 10**9


@pytest.fixture(scope="module")
def t() -> Tiny:
    return tiny()


@pytest.fixture(scope="module")
def run_dir(t: Tiny, tmp_path_factory: pytest.TempPathFactory) -> Path:
    return save_run(t, tmp_path_factory.mktemp("run"))


@pytest.fixture
def spans() -> InMemorySpanExporter:
    return InMemorySpanExporter()


@pytest.fixture
def client(run_dir: Path, spans: InMemorySpanExporter) -> Iterator[TestClient]:
    app = create_app(Settings(run_dir=run_dir, max_streams=8, max_horizon_s=5),
                     span_processors=[SimpleSpanProcessor(spans)])
    with TestClient(app) as c:
        yield c


def _levels(side: dict) -> list[dict[str, int]]:
    return [{"price": int(p), "size": int(s)} for p, s in side.items()]


def body(t: Tiny, **kw: object) -> dict:
    """Snapshot 40 messages before the end of the synthetic stream, the rest as updates."""
    ts = replay(t.events).states["ts_ns"].to_numpy()
    cut = int(ts[-40])
    b = book_at(t.events, cut)
    ups = t.events.filter((pl.col("exchange_ts_ns") >= cut) & (pl.col("flags") == 0))
    d = {"book": {"ts_ns": cut - 1, "bids": _levels(b.sides[0]), "asks": _levels(b.sides[1])},
         "updates": [{"side": "bid" if r[0] == 0 else "ask", "price": r[1], "size": r[2],
                      "ts_ns": r[3]} for r in ups.select("side", "price", "size",
                                                          "exchange_ts_ns").iter_rows()],
         "horizon_s": 1.0, "n_streams": 3, "seed": 1}
    d.update(kw)
    return d


def test_health_and_model_info(client: TestClient, t: Tiny) -> None:
    assert client.get("/healthz").json() == {"status": "ok"}
    info = client.get("/model").json()
    assert info["layout"] == "touch_dt" and info["params"] == t.model.n_params()
    assert info["device"] == "cpu"


def test_simulate_without_order(client: TestClient, t: Tiny) -> None:
    r = client.post("/simulate", json=body(t))
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["with_order"] is None and d["impact"] is None and d["fills"] is None
    arm = d["without_order"]
    n_grid = len(d["grid_ts_ns"])
    assert n_grid == 11  # 0..1 s every 100 ms
    assert len(arm["mid2"]) == 3 and all(len(x) == n_grid for x in arm["mid2"])
    assert arm["mean_mid_change_ticks"][0] == 0.0
    assert all(s["invalid"] == 0 for s in arm["stats"])  # full mask
    assert not d["meta"]["cold_start"] and d["meta"]["prompt_tokens"] == t.model.c.ctx


def test_simulate_with_order_pairs_arms(client: TestClient, t: Tiny) -> None:
    order = {"side": "buy", "size": 5 * 10**7, "delay_ms": 300}
    plain = client.post("/simulate", json=body(t, include_events=True)).json()
    d = client.post("/simulate", json=body(t, order=order, include_events=True,
                                           impact_horizons_s=[0.1, 0.5, 5.0])).json()
    # the no-order arm is unchanged by the order (same seed, same streams)
    assert d["without_order"]["mid2"] == plain["without_order"]["mid2"]
    assert d["without_order"]["events"] == plain["without_order"]["events"]
    w = d["with_order"]
    assert w["pairs"] == [0, 1, 2] and len(d["fills"]) == 3
    assert all(f["filled"] > 0 and f["tokens"] > 0 for f in d["fills"])
    imp = d["impact"]
    assert imp["n_pairs"][:2] == [3, 3]
    assert imp["mean_ticks"][2] is None  # 5 s after the order is past the 1 s horizon
    start = d["meta"]["start_ts_ns"]
    before = [i for i, g in enumerate(d["grid_ts_ns"]) if g < start + 3 * 10**8]
    assert all(imp["path_mean_ticks"][i] == 0.0 for i in before)  # identical before


def test_cold_start_without_updates(client: TestClient, t: Tiny) -> None:
    d = client.post("/simulate", json=body(t, updates=[])).json()
    assert d["meta"]["cold_start"] and d["meta"]["prompt_tokens"] > 0


def test_same_seed_same_result(client: TestClient, t: Tiny) -> None:
    a, b, c = (client.post("/simulate", json=body(t, seed=s, include_events=True)).json()
               for s in (4, 4, 5))
    assert a["without_order"]["mid2"] == b["without_order"]["mid2"]
    assert a["without_order"]["stats"] == b["without_order"]["stats"]
    assert a["meta"]["steps"] == b["meta"]["steps"]
    assert a["without_order"]["events"] != c["without_order"]["events"]


@pytest.mark.parametrize(("patch", "code"), [
    ({"n_streams": 9}, 422),  # over max_streams
    ({"horizon_s": 6}, 422),  # over max_horizon_s
    ({"order": {"side": "buy", "size": 1, "delay_ms": 2000}}, 422),  # after the horizon
    ({"order": {"side": "buy", "size": 0}}, 422),
    ({"order": {"side": "hold", "size": 1}}, 422),
    ({"temperature": 0}, 422),
    ({"mask": "sometimes"}, 422),
    ({"extra": 1}, 422),
])
def test_rejects_bad_requests(client: TestClient, t: Tiny, patch: dict, code: int) -> None:
    assert client.post("/simulate", json=body(t, **patch)).status_code == code


def test_rejects_crossed_and_off_grid_books(client: TestClient, t: Tiny) -> None:
    b = body(t, updates=[])
    best_ask = min(x["price"] for x in b["book"]["asks"])
    crossed = {**b, "book": {**b["book"], "bids": [{"price": best_ask, "size": 1}]}}
    assert client.post("/simulate", json=crossed).status_code == 422
    off = {**b, "book": {**b["book"], "bids": [{"price": best_ask - 1, "size": 1}]}}
    r = client.post("/simulate", json=off)
    assert r.status_code == 422 and "tick" in r.text


def test_traces_cover_the_request(client: TestClient, t: Tiny,
                                  spans: InMemorySpanExporter) -> None:
    order = {"side": "sell", "size": 10**7, "delay_ms": 100}
    assert client.post("/simulate", json=body(t, order=order)).status_code == 200
    names = {s.name for s in spans.get_finished_spans()}
    assert {"POST /simulate", "simulate.prepare", "simulate.rollout", "rollout.prime",
            "rollout.sample", "simulate.summarize"} <= names
    ro = next(s for s in spans.get_finished_spans() if s.name == "simulate.rollout")
    assert ro.attributes is not None and ro.attributes["has_order"] is True
    root = next(s for s in spans.get_finished_spans() if s.name == "POST /simulate")
    assert ro.context.trace_id == root.context.trace_id


def test_store_refuses_mps_and_mismatched_runs(run_dir: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        check_device("mps")
    with pytest.raises(ValueError):
        load_run(run_dir, "mps")
    other = save_run(tiny("mid_block"), tmp_path / "mb")
    (other / "tokenizer.json").write_bytes((run_dir / "tokenizer.json").read_bytes())
    with pytest.raises(ValueError):
        load_run(other)


def test_app_without_run_dir_fails_at_startup() -> None:
    with pytest.raises(RuntimeError), TestClient(create_app(Settings(run_dir=None))):
        pass


def test_serves_a_model_with_spread_and_activity_inputs(tmp_path: Path) -> None:
    """A run trained with --spread-feature --activity-feature, warm and cold start."""
    import torch

    from counterflow.model import EventGPT, config_for
    from counterflow.tokenizer import N_ACTIVITY, N_SPREAD

    t = tiny()
    torch.manual_seed(1)
    t.model = EventGPT(config_for(t.tok.layout, ctx=60, d_model=32, n_layers=1, n_heads=2,
                                  d_ff=64, n_spread=N_SPREAD, n_activity=N_ACTIVITY)).eval()
    run = save_run(t, tmp_path / "featured")
    app = create_app(Settings(run_dir=run, max_streams=8, max_horizon_s=5))
    order = {"side": "buy", "size": 2 * 10**6, "delay_ms": 300}
    with TestClient(app) as c:
        info = c.get("/model").json()["config"]
        assert (info["n_spread"], info["n_activity"]) == (N_SPREAD, N_ACTIVITY)
        for kw in ({}, {"updates": []}):
            r = c.post("/simulate", json=body(t, order=order, **kw))
            assert r.status_code == 200, r.text
            d = r.json()
            assert d["meta"]["cold_start"] == ("updates" in kw)
            for arm in (d["without_order"], d["with_order"]):
                assert all(s["invalid"] == 0 for s in arm["stats"])
