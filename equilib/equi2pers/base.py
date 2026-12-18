#!/usr/bin/env python3

from typing import Dict, Union

import numpy as np

import torch

from equilib.torch_utils.intrinsic import FieldOfView
from equilib.torch_utils.rotation import Rotation

from .numpy import get_bounding_fov as get_bfov_numpy, run as run_numpy
from .torch import get_bounding_fov as get_bfov_torch, run as run_torch

__all__ = ["Equi2Pers", "equi2pers"]

ArrayLike = Union[np.ndarray, torch.Tensor]
Rot = Union[Rotation, list[Rotation]]


class Equi2Pers(object):
    """
    params:
    - height, width (int): perspective size
    - fov_x (float or scalar tensor): horizontal field of view in degrees.
      Scalar tensors are supported for PyTorch inputs.
    - skew (float): skew intrinsic parameter
    - sampling_method (str)
    - z_down (bool)
    - mode (str)
    - clip_output (bool)

    inputs:
    - equi (np.ndarray, torch.Tensor)
    - rot (dict, list): Dict[str, float]

    returns:
    - pers (np.ndarray, torch.Tensor)

    """

    def __init__(
        self,
        height: int,
        width: int,
        fov_x: FieldOfView,
        skew: float = 0.0,
        z_down: bool = False,
        mode: str = "bilinear",
        clip_output: bool = True,
    ) -> None:
        self.height = height
        self.width = width
        self.fov_x = fov_x
        self.skew = skew
        self.mode = mode
        self.z_down = z_down
        self.clip_output = clip_output
        # cache for the rotation-invariant grid prep (`m`, `G`), keyed by input
        # shape/dtype; reused across calls since the config above is fixed.
        self._cache: Dict = {}

    def __call__(self, equi: ArrayLike, rots: Rot, **kwargs) -> ArrayLike:
        return equi2pers(
            equi=equi,
            rots=rots,
            height=self.height,
            width=self.width,
            fov_x=self.fov_x,
            skew=self.skew,
            z_down=self.z_down,
            mode=self.mode,
            clip_output=self.clip_output,
            cache=self._cache,
            **kwargs,
        )

    def get_bounding_fov(self, equi: ArrayLike, rots: Rot) -> ArrayLike:
        return get_bounding_fov(
            equi=equi,
            rots=rots,
            height=self.height,
            width=self.width,
            fov_x=self.fov_x,
            skew=self.skew,
            z_down=self.z_down,
        )


def equi2pers(
    equi: ArrayLike,
    rots: Rot,
    height: int,
    width: int,
    fov_x: FieldOfView,
    skew: float = 0.0,
    mode: str = "bilinear",
    z_down: bool = False,
    clip_output: bool = True,
    **kwargs,
) -> ArrayLike:
    """
    params:
    - equi
    - rots: roll, pitch and yaw angles in radians. Scalar angle tensors are
      supported for PyTorch inputs.
    - height, width (int): perspective size
    - fov_x (float or scalar tensor): horizontal field of view in degrees.
      Scalar tensors are supported for PyTorch inputs.
    - z_down (bool)
    - skew (float): skew intrinsic parameter

    returns:
    - pers (np.ndarray, torch.Tensor)

    """

    _type = None
    if isinstance(equi, np.ndarray):
        _type = "numpy"
    elif torch.is_tensor(equi):
        _type = "torch"
    else:
        raise ValueError

    is_single = False
    if len(equi.shape) == 3 and isinstance(rots, dict):
        # probably the input was a single image
        equi = equi[None, ...]
        rots = [rots]
        is_single = True
    elif len(equi.shape) == 3:
        # probably a grayscale image
        equi = equi[:, None, ...]

    assert isinstance(rots, list), "ERR: rots is not a list"
    if _type == "numpy":
        out = run_numpy(
            equi=equi,
            rots=rots,
            height=height,
            width=width,
            fov_x=fov_x,
            skew=skew,
            z_down=z_down,
            clip_output=clip_output,
            mode=mode,
            **kwargs,
        )
    elif _type == "torch":
        out = run_torch(
            equi=equi,
            rots=rots,
            height=height,
            width=width,
            fov_x=fov_x,
            skew=skew,
            z_down=z_down,
            clip_output=clip_output,
            mode=mode,
            **kwargs,
        )
    else:
        raise ValueError

    # make sure that the output batch dim is removed if it's only a single image
    if is_single:
        out = out.squeeze(0)

    return out


def get_bounding_fov(
    equi: ArrayLike,
    rots: Rot,
    height: int,
    width: int,
    fov_x: FieldOfView,
    skew: float = 0.0,
    z_down: bool = False,
) -> np.ndarray:
    _type = None
    if isinstance(equi, np.ndarray):
        _type = "numpy"
    elif torch.is_tensor(equi):
        _type = "torch"
    else:
        raise ValueError

    is_single = False
    if len(equi.shape) == 3 and isinstance(rots, dict):
        # probably the input was a single image
        equi = equi[None, ...]
        rots = [rots]
        is_single = True
    elif len(equi.shape) == 3:
        # probably a grayscale image
        equi = equi[:, None, ...]

    assert isinstance(rots, list), "ERR: rots is not a list"
    if _type == "numpy":
        out = get_bfov_numpy(
            equi=equi,
            rots=rots,
            height=height,
            width=width,
            fov_x=fov_x,
            skew=skew,
            z_down=z_down,
        )
    elif _type == "torch":
        out = get_bfov_torch(
            equi=equi,
            rots=rots,
            height=height,
            width=width,
            fov_x=fov_x,
            skew=skew,
            z_down=z_down,
        )
    else:
        raise ValueError

    # make sure that the output batch dim is removed if it's only a single image
    if is_single:
        out = out.squeeze(0)

    return out
