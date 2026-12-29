import numpy as np
import pytest

from almagest.core import source_id


def test_round_trip_exact():
    ids = np.array([0, 1, 2**31 - 1, 2**31, 2**32 - 1, 2**32, 2**53, 2**53 + 1, 5853498713190525696,
                    6917528997577384320 + 1, 2**63 - 1, -1], dtype=np.int64)
    high, low = source_id.split(ids)
    assert high.dtype == low.dtype == np.int32
    assert np.array_equal(source_id.join(high, low), ids)


def test_round_trip_random():
    ids = np.random.default_rng(1).integers(0, 2**63 - 1, 100_000, dtype=np.int64)
    assert np.array_equal(source_id.join(*source_id.split(ids)), ids)


def test_values_above_2_53_would_not_survive_a_float():
    assert int(np.float64(2**53 + 1)) != 2**53 + 1


def test_floats_are_refused():
    with pytest.raises(TypeError):
        source_id.split(np.array([1.0]))
