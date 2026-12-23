"""Loading a trained run: the tokenizer and the checkpoint scripts/train.py writes."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import torch

from counterflow.model import EventGPT, ModelConfig
from counterflow.serve.config import check_device
from counterflow.tokenizer import Tokenizer


@dataclass
class LoadedModel:
    model: EventGPT
    tok: Tokenizer
    step: int | None
    val_loss: float | None
    source: str

    def info(self) -> dict[str, object]:
        c = self.model.c
        return {"source": self.source, "layout": self.tok.layout.name, "tick": self.tok.tick,
                "params": self.model.n_params(), "config": c.to_dict(),
                "checkpoint_step": self.step,
                "checkpoint_val_loss": (self.val_loss if self.val_loss is not None
                                        and math.isfinite(self.val_loss) else None),
                "device": str(next(self.model.parameters()).device)}


def load_run(run_dir: str | Path, device: str = "cpu") -> LoadedModel:
    """Load run_dir/tokenizer.json and run_dir/model.pt onto `device` (cpu or cuda)."""
    run = Path(run_dir)
    dev = torch.device(check_device(device))
    tok = Tokenizer.load(run / "tokenizer.json")
    ck = torch.load(run / "model.pt", map_location="cpu", weights_only=True)
    cfg = ModelConfig(**ck["config"])
    if cfg.vocab_size != tok.layout.vocab_size or cfg.tokens_per_event != tok.tokens_per_event:
        raise ValueError(f"{run}: checkpoint and tokenizer layouts differ")
    model = EventGPT(cfg)
    model.load_state_dict(ck["state"])
    model.to(dev).eval()
    return LoadedModel(model, tok, ck.get("step"), ck.get("val_loss"), str(run))
