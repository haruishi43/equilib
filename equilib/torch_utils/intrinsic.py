#!/usr/bin/env python3

from typing import Union

import torch

FieldOfView = Union[float, torch.Tensor]

pi = torch.Tensor([3.14159265358979323846])


def deg2rad(tensor: torch.Tensor) -> torch.Tensor:
    """Function that converts angles from degrees to radians"""
    return tensor * pi.to(tensor.device).type(tensor.dtype) / 180.0


def create_intrinsic_matrix(
    height: int,
    width: int,
    fov_x: FieldOfView,
    skew: float,
    dtype: torch.dtype = torch.float32,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """Create intrinsic matrix

    params:
    - height, width (int)
    - fov_x (float or scalar tensor): horizontal field of view in degrees
    - skew (float): 0.0
    - dtype (torch.dtype): torch.float32
    - device (torch.device): torch.device("cpu")

    returns:
    - K (torch.tensor): 3x3 intrinsic matrix
    """
    fov = torch.as_tensor(fov_x, dtype=dtype)
    f = width / (2 * torch.tan(deg2rad(fov) / 2))
    K = torch.tensor(
        [[0.0, skew, width / 2], [0.0, 0.0, height / 2], [0.0, 0.0, 1.0]],
        dtype=dtype,
        device=device,
    )
    K.diagonal()[:2] = f.reshape(()).to(device=device)
    return K
