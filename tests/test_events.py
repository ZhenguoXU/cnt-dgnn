import pytest

from cnt_dgnn.events import prepare, sample


def test_chronology_and_negative_sampling():
    rows = sample()
    n, train, test = prepare(rows, 42)
    assert train[-1][0].time < test[0][0].time
    assert all(0 <= j < n and j not in (r.source, r.target) for r, j in train + test)
    assert prepare(rows, 42) == prepare(rows, 42)
    with pytest.raises(ValueError, match="increasing"):
        prepare(rows[::-1], 42)
    with pytest.raises(ValueError, match="increasing"):
        prepare([rows[0]] + rows, 42)
