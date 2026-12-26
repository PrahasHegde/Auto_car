import numpy as np
import pytest

from src.sim.images import bgra_to_bgr


def test_drops_alpha_and_keeps_layout() -> None:
    bgra = np.arange(2 * 3 * 4, dtype=np.uint8).reshape(2, 3, 4)
    bgr = bgra_to_bgr(bgra.tobytes(), width=3, height=2)
    assert bgr.shape == (2, 3, 3)
    np.testing.assert_array_equal(bgr, bgra[:, :, :3])


def test_result_does_not_share_the_source_buffer() -> None:
    raw = bytearray(4)
    bgr = bgra_to_bgr(memoryview(raw), width=1, height=1)
    raw[0] = 255
    assert bgr[0, 0, 0] == 0


def test_wrong_size_is_rejected() -> None:
    with pytest.raises(ValueError, match="expected"):
        bgra_to_bgr(bytes(10), width=3, height=2)
