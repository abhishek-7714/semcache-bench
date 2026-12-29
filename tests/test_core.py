import numpy as np

from semcache_bench.core import LIMITS, THRESHOLDS, Record, unit


def test_unit_scales_rows_and_keeps_zero_rows():
    a = unit([[3.0, 4.0], [0.0, 0.0]])
    assert a.dtype == np.float32
    assert np.allclose(a[0], [0.6, 0.8])
    assert np.allclose(a[1], [0.0, 0.0])


def test_record_right_and_hit():
    hit = Record("a", "g1", True, "g1", 0.0, None)
    wrong = Record("b", "g2", False, "g1", 0.0, None)
    miss = Record("c", "g3", False, None, 0.0, 0.0)
    assert hit.hit and hit.right
    assert wrong.hit and not wrong.right
    assert not miss.hit and not miss.right


def test_sweep_and_limits():
    assert THRESHOLDS[0] == 0.80 and THRESHOLDS[-1] == 0.98
    assert LIMITS == (0.005, 0.01, 0.02, 0.05)
