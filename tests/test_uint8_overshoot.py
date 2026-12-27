#!/usr/bin/env python3

import numpy as np

import torch

import pytest

from equilib import cube2equi, equi2cube, equi2equi, equi2pers, pers2equi

ROT = {"roll": 0.0, "pitch": 0.0, "yaw": 0.01}

TRANSFORMS = {
    "cube2equi": lambda x, **kw: cube2equi(
        x[:, :32, :192], "horizon", height=64, width=128, **kw
    ),
    "equi2cube": lambda x, **kw: equi2cube(
        x, ROT, w_face=32, cube_format="horizon", **kw
    ),
    "equi2equi": lambda x, **kw: equi2equi(x, ROT, **kw),
    "equi2pers": lambda x, **kw: equi2pers(
        x, ROT, height=32, width=48, fov_x=90.0, **kw
    ),
    "pers2equi": lambda x, **kw: pers2equi(
        x, ROT, height=64, width=128, fov_x=90.0, **kw
    ),
}

# `cube2equi` ignores `mode` for numpy and is always bilinear (no overshoot)
CASES = [(name, torch.from_numpy) for name in TRANSFORMS] + [
    (name, np.asarray) for name in TRANSFORMS if name != "cube2equi"
]


@pytest.mark.parametrize("name, to_input", CASES)
def test_bicubic_overshoot_saturates_for_uint8(name, to_input):
    # black and white stripes, so that bicubic overshoots at every edge
    img = np.zeros((1, 96, 192), dtype=np.uint8)
    img[..., np.arange(192) % 16 >= 8] = 255

    transform = TRANSFORMS[name]
    out = np.asarray(transform(to_input(img), mode="bicubic"))
    ref = np.asarray(
        transform(
            to_input(img.astype(np.float32)), mode="bicubic", clip_output=False
        )
    )

    assert ref.min() < -1 and ref.max() > 256
    assert out.dtype == np.uint8
    expected = np.rint(np.clip(ref, 0, 255)).astype(np.uint8)
    np.testing.assert_array_equal(out, expected)


@pytest.mark.parametrize("to_input", [np.asarray, torch.from_numpy])
@pytest.mark.parametrize("name", list(TRANSFORMS))
def test_uint8_is_rounded_to_nearest(name, to_input):
    img = np.random.default_rng(0).integers(0, 256, (3, 96, 192))

    transform = TRANSFORMS[name]
    out = np.asarray(transform(to_input(img.astype(np.uint8))))
    ref = np.asarray(transform(to_input(img.astype(np.float32))))

    assert out.dtype == np.uint8
    np.testing.assert_array_equal(out, np.rint(ref).astype(np.uint8))
