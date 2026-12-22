import polars as pl
import pytest
from synth import random_stream


@pytest.fixture
def stream() -> pl.DataFrame:
    return random_stream()
