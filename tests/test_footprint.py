import sys

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="macOS only")

from gemma_streaming.system.footprint import FootprintSampler, diskio_bytes_read, phys_footprint


def test_phys_footprint_positive_and_plausible():
    v = phys_footprint()
    assert 1_000_000 < v < 200_000_000_000  # >1MB, <200GB


def test_diskio_counter_monotonic():
    a = diskio_bytes_read()
    open("/usr/share/dict/words", "rb").read(1 << 20)
    assert diskio_bytes_read() >= a


def test_sampler_collects():
    s = FootprintSampler(interval_s=0.01)
    s.start()
    _ = [bytearray(1 << 20) for _ in range(20)]
    out = s.stop()
    assert out["footprint_peak"] > 0 and len(out["samples"]) >= 1
