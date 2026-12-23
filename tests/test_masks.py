import pytest
from synth import random_stream

from counterflow.book import book_at, replay
from counterflow.masks import event_masks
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
