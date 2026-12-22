import numpy as np

from vektorran.core.rng import RngStreams


def test_reproducible():
    a, b = RngStreams(42), RngStreams(42)
    assert np.array_equal(a["fading"].random(10), b["fading"].random(10))
    assert not np.array_equal(RngStreams(43)["fading"].random(10), RngStreams(42)["fading"].random(10))


def test_streams_independent_of_each_other_and_of_usage():
    a = RngStreams(1)
    x = a["traffic"].random(5)
    b = RngStreams(1)
    b["scheduler"].random(1000)  # heavy use of another stream
    b["new_purpose"].random(10)
    assert np.array_equal(b["traffic"].random(5), x)


def test_streams_uncorrelated():
    s = RngStreams(7)
    names = ["deployment", "mobility", "channel", "fading", "traffic", "link", "scheduler"]
    data = np.array([s.fresh(n).standard_normal(20000) for n in names])
    c = np.corrcoef(data)
    off = c[~np.eye(len(names), dtype=bool)]
    assert np.all(np.abs(off) < 0.04)
    assert len({tuple(d[:4]) for d in data}) == len(names)


def test_sub_index_and_describe():
    s = RngStreams(3)
    assert not np.array_equal(s.get("traffic", 1).random(4), s.get("traffic", 0).random(4))
    d = s.describe()
    assert d["master_seed"] == 3 and "traffic" in d["purposes_used"]
    assert RngStreams(None).seed >= 0
