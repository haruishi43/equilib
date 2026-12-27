#!/usr/bin/env python3

import numpy as np

import torch

import pytest

from equilib import pers2equi


@pytest.mark.parametrize("to_input", [np.asarray, torch.from_numpy])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_area_outside_of_fov_is_zero(to_input, dtype):
    pers = np.ones((3, 32, 32), dtype=dtype)
    rot = {"roll": 0.0, "pitch": 0.0, "yaw": 0.0}

    out = pers2equi(to_input(pers), rot, height=64, width=128, fov_x=90.0)

    # column 0 is at longitude -pi, behind the camera
    assert np.all(np.asarray(out)[:, 32, 0] == 0)
    np.testing.assert_allclose(np.asarray(out)[:, 32, 64], 1)
