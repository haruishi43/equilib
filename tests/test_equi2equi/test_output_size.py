#!/usr/bin/env python3

import numpy as np

import torch

import pytest

from equilib import Equi2Equi, equi2equi

ROT = {"roll": 0.1, "pitch": 0.2, "yaw": 0.3}


@pytest.mark.parametrize("to_input", [np.asarray, torch.from_numpy])
@pytest.mark.parametrize(
    "init_size, call_size, expected",
    [
        ((16, 32), {}, (16, 32)),
        ((16, 32), {"height": 8, "width": 24}, (8, 24)),
        ((None, None), {}, (32, 64)),
    ],
)
def test_class_output_size(to_input, init_size, call_size, expected):
    src = to_input(np.random.default_rng(0).random((3, 32, 64)))

    out = Equi2Equi(*init_size)(src, ROT, **call_size)

    assert tuple(out.shape) == (3, *expected)
    np.testing.assert_array_equal(
        np.asarray(out),
        np.asarray(equi2equi(src, ROT, height=expected[0], width=expected[1])),
    )
