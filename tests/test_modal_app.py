import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("modal")  # the optional 'deploy' extra; CI installs it

APP = Path(__file__).parent.parent / "deploy" / "modal_app.py"


def load(monkeypatch: pytest.MonkeyPatch, **env: str):  # type: ignore[no-untyped-def]
    """Import deploy/modal_app.py with CF_* env set, capturing the App.function kwargs."""
    import modal

    for k, v in env.items():
        monkeypatch.setenv(k, v)
    seen: dict[str, object] = {}
    real = modal.App.function

    def spy(self, **kw):  # type: ignore[no-untyped-def]
        seen.update(kw)
        return real(self, **kw)

    monkeypatch.setattr(modal.App, "function", spy)
    spec = importlib.util.spec_from_file_location("modal_app_under_test", APP)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.seen = seen
    return mod


def test_imports_without_a_modal_account_and_scales_to_zero(
        monkeypatch: pytest.MonkeyPatch) -> None:
    m = load(monkeypatch)
    assert m.app.name == "counterflow"
    assert m.seen["min_containers"] == 0  # scale to zero
    assert m.seen["max_containers"] == 2  # a cost cap by default
    assert m.seen["gpu"] is None
    assert m.seen["volumes"] == {"/runs": m.runs}
    assert m.RUN_DIR == "/runs/phase2"


def test_checkpoint_path_and_gpu_are_config(monkeypatch: pytest.MonkeyPatch) -> None:
    m = load(monkeypatch, CF_RUN_DIR="/data/other/best", CF_MODAL_GPU="T4",
             CF_MODAL_MAX_CONTAINERS="5")
    assert m.RUN_DIR == "/data/other/best" and m.seen["gpu"] == "T4"
    assert m.seen["max_containers"] == 5 and m.seen["volumes"] == {"/data/other": m.runs}
