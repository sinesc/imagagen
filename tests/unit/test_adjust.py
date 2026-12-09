"""Colour adjustment math (imagagen/adjust.py).

The frontend previews the same pipeline in JS, so the order of the stages and
the clamping behaviour are pinned here.
"""

import numpy as np

from imagagen.adjust import adjust_array, temperature_gains


def _img(px: tuple[int, int, int], size: tuple[int, int] = (2, 2)) -> np.ndarray:
    arr = np.zeros((size[1], size[0], 3), np.uint8)
    arr[:, :] = px
    return arr


def test_neutral_params_are_identical():
    src = _img((20, 30, 40))
    out = adjust_array(src)
    assert np.array_equal(out, src)


def test_input_is_not_modified():
    src = _img((20, 30, 40))
    adjust_array(src, brightness=2.0, saturation=0.0, temperature=50.0)
    assert np.array_equal(src, _img((20, 30, 40)))


def test_output_dtype_and_shape():
    src = _img((20, 30, 40), (5, 3))
    out = adjust_array(src, brightness=1.5, contrast=1.5, saturation=0.5,
                       temperature=30.0)
    assert out.dtype == np.uint8
    assert out.shape == src.shape


def test_brightness_multiplies_and_clamps():
    assert adjust_array(_img((20, 30, 40)), brightness=2.0)[0, 0].tolist() == [40, 60, 80]
    assert adjust_array(_img((20, 30, 40)), brightness=0.5)[0, 0].tolist() == [10, 15, 20]
    # clamped at the top
    assert adjust_array(_img((200, 220, 240)), brightness=2.0)[0, 0].tolist() == [255, 255, 255]


def test_contrast_pivots_on_mid_grey():
    assert adjust_array(_img((128, 128, 128)), contrast=2.0)[0, 0].tolist() == [128, 128, 128]
    # away from grey, clamped at 255
    assert adjust_array(_img((200, 128, 60)), contrast=2.0)[0, 0].tolist() == [255, 128, 0]
    # toward grey
    assert adjust_array(_img((200, 128, 60)), contrast=0.5)[0, 0].tolist() == [164, 128, 94]


def test_saturation_zero_is_grey():
    # temperature/brightness/contrast run first, the grey is their luma
    out = adjust_array(_img((20, 30, 40)), saturation=0.0)[0, 0]
    lum = 20 * 0.299 + 30 * 0.587 + 40 * 0.114
    assert out.tolist() == [round(lum)] * 3


def test_saturation_above_one_spreads_away_from_grey():
    src = _img((200, 128, 60))
    px = src[0, 0]
    grey = adjust_array(src, saturation=0.0)[0, 0]
    out = adjust_array(src, saturation=2.0)[0, 0]
    assert out[0] > px[0] and out[2] < px[2]
    assert abs(int(out[0]) - grey[0]) > abs(int(px[0]) - grey[0])


def test_temperature_warm_and_cool_are_inverse():
    assert temperature_gains(0.0) == (1.0, 1.0, 1.0)
    warm = adjust_array(_img((120, 120, 120)), temperature=100.0)[0, 0]
    cool = adjust_array(_img((120, 120, 120)), temperature=-100.0)[0, 0]
    assert warm[0] > 120 and warm[2] < 120
    assert cool[0] < 120 and cool[2] > 120
    # green moves only slightly, and opposite to the warm direction
    assert warm[1] < 120 < cool[1]


def test_stage_order_temperature_before_brightness():
    # brightness is applied AFTER the temperature gains: a pure gain of the
    # two stages must equal gain * brightness per channel
    out = adjust_array(_img((100, 100, 100)), brightness=1.5, temperature=100.0)
    gr, gg, gb = temperature_gains(100.0)
    assert out[0, 0].tolist() == [round(100 * gr * 1.5), round(100 * gg * 1.5),
                                  round(100 * gb * 1.5)]
