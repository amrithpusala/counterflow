import copy
import json
from pathlib import Path

from counterflow.fidelity import METRICS, check, load_reports, make_baseline, summarize


def _stream(ks: float, w1n: float, gap: float = 0.1) -> dict:
    return {m: {"w1": 1.0, "w1_norm": w1n, "ks": ks, "n_ref": 10, "n_other": 10}
            for m in METRICS} | {"acf_gap": gap}


def results(model_ks: float = 0.5, model_w1: float = 10.0, invalid: int = 0,
            window: int = 360) -> dict:
    return {"window": {"start_ns": 0, "end_ns": window, "seconds": window},
            "rows": {"noise floor (real 18-24 min)": [_stream(0.02, 0.05, 0.05)],
                     "model": [_stream(model_ks - 0.01, model_w1), _stream(model_ks + 0.01,
                                                                           model_w1)]},
            "sim_stats": {"model": [{"invalid": invalid}, {"invalid": invalid}]}}


def gate(cur: dict, base: dict | None = None):  # type: ignore[no-untyped-def]
    b = make_baseline({"r/results.json": base or results()})
    return check(b, {"r/results.json": cur})


def test_same_numbers_pass() -> None:
    r = gate(results())
    assert r.ok and r.checked == 2 * (2 * len(METRICS) + 1) + 1


def test_summarize_averages_streams() -> None:
    s = summarize(results(model_ks=0.5))
    assert abs(s["rows"]["model"]["spread/ks"] - 0.5) < 1e-12
    assert s["rows"]["model"]["invalid"] == 0


def test_small_noise_passes_and_regression_fails() -> None:
    assert gate(results(model_ks=0.53)).ok  # within max(0.02, 2 x 0.02 floor) = 0.04
    r = gate(results(model_ks=0.6))
    assert not r.ok and any("model" in f and "/ks" in f for f in r.failures)


def test_w1_tolerance_is_relative_plus_floor() -> None:
    assert gate(results(model_w1=10.9)).ok  # 10 * 1.1 + 2 * 0.05 = 11.1
    assert not gate(results(model_w1=11.5)).ok


def test_improvements_never_fail() -> None:
    assert gate(results(model_ks=0.1, model_w1=1.0)).ok


def test_invalid_zero_must_stay_zero() -> None:
    assert not gate(results(invalid=1)).ok
    assert gate(results(invalid=105), base=results(invalid=100)).ok
    assert not gate(results(invalid=120), base=results(invalid=100)).ok


def test_missing_or_nan_or_moved_window_fails() -> None:
    cur = results()
    del cur["rows"]["model"]
    assert any("missing" in f for f in gate(cur).failures)
    cur = results()
    cur["rows"]["model"][0]["spread"]["ks"] = float("nan")
    cur["rows"]["model"][1]["spread"]["ks"] = float("nan")
    assert not gate(cur).ok
    assert any("window" in f for f in gate(results(window=600)).failures)
    b = make_baseline({"r/results.json": results()})
    assert any("report missing" in f for f in check(b, {}).failures)


def test_unbaselined_reports_are_reported_not_failed() -> None:
    b = make_baseline({"r/results.json": results()})
    r = check(b, {"r/results.json": results(), "new/results.json": results()})
    assert r.ok and r.unbaselined == ["new/results.json"]


def test_committed_reports_pass_their_baseline() -> None:
    """The gate CI runs: committed reports vs the committed baseline."""
    root = Path(__file__).parent.parent / "reports"
    base = json.loads((root / "fidelity_baseline.json").read_text())
    cur = {k: v for k, v in load_reports(root).items() if "rows" in v}
    r = check(base, cur)
    assert r.ok, r.failures
    assert set(base["reports"]) == set(cur)
    assert r.checked > 0


def test_tolerance_override_in_baseline() -> None:
    b = make_baseline({"r/results.json": results()})
    b2 = copy.deepcopy(b)
    b2["tolerance"]["ks_abs"] = 0.2
    b2["tolerance"]["floor_mult"] = 0.0
    cur = {"r/results.json": results(model_ks=0.65)}
    assert not check(b, cur).ok and check(b2, cur).ok
