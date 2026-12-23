import pytest
from synth import random_stream

from counterflow.book import book_at, replay
from counterflow.masks import allowed_matrix, event_masks
from counterflow.tokenizer import LAYOUTS, Tokenizer


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
@pytest.mark.parametrize("mask", ["levels", "full"])
def test_real_tokens_are_never_masked(layout: str, mask: str) -> None:
    """The generation mask must allow every real event (in canonical order)."""
    ev = random_stream(n_msgs=300, seed=4)
    r = replay(ev)
    f = r.frame.filter(r.frame["ts_ns"].is_in(
        r.frame.group_by("ts_ns").len().filter(r.frame.group_by("ts_ns").len()["len"] > 0)
        ["ts_ns"].implode()))
    tok = Tokenizer.fit(f, layout)
    em = event_masks(tok, f, tok.encode(f), book_at(ev, int(f["ts_ns"][0])), mask, events=ev)
    assert (em.row >= 0).sum() > 100
    assert sum(em.violations.values()) - em.violations["ref_mismatch"] == 0, em.violations


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_allowed_matrix_keeps_every_real_target(layout: str) -> None:
    """The masked loss is finite: each real token is allowed at its own position, and the
    mask removes something at constrained positions."""
    import torch

    ev = random_stream(n_msgs=300, seed=6)
    f = replay(ev).frame
    tok = Tokenizer.fit(f, layout)
    toks = tok.encode(f)
    em = event_masks(tok, f, toks, book_at(ev, int(f["ts_ns"][0])), "levels", events=ev)
    pos = torch.arange(len(toks))
    tpe = tok.tokens_per_event
    allowed = allowed_matrix(em, pos // tpe, pos % tpe, tok.layout, tok.layout.vocab_size)
    assert allowed[pos, torch.from_numpy(toks)].all()
    assert (~allowed).any(dim=1).sum() >= (em.row >= 0).sum()
