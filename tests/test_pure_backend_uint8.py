import numpy as np
import pytest
import torch

from equilib import cube2equi, equi2cube, equi2equi, equi2pers, pers2equi

# smooth, seam-free and away from 0/255, so that bicubic does not overshoot
_X = np.arange(512) * 2 * np.pi / 512
IMAGE = torch.from_numpy(
    np.tile(128 + 100 * np.sin(_X), (3, 256, 1)).astype(np.uint8)
)
ROT = {"roll": 0.0, "pitch": 0.3, "yaw": 0.5}

TRANSFORMS = {
    "equi2equi": lambda x, **kw: equi2equi(x, ROT, **kw),
    "equi2pers": lambda x, **kw: equi2pers(
        x, ROT, height=32, width=48, fov_x=90.0, **kw
    ),
    "equi2cube": lambda x, **kw: equi2cube(
        x, ROT, w_face=32, cube_format="horizon", **kw
    ),
    "pers2equi": lambda x, **kw: pers2equi(
        x, ROT, height=64, width=128, fov_x=90.0, **kw
    ),
    "cube2equi": lambda x, **kw: cube2equi(
        x[:, :64, :384], "horizon", height=64, width=128, **kw
    ),
}


@pytest.mark.parametrize("mode", ["nearest", "bilinear", "bicubic"])
@pytest.mark.parametrize("name", list(TRANSFORMS))
def test_uint8_matches_float_with_pure_backend(name, mode):
    transform = TRANSFORMS[name]
    # no clipping, which only applies to float inputs
    kwargs = {"mode": mode, "backend": "pure", "clip_output": False}
    out = transform(IMAGE.clone(), **kwargs)
    ref = transform(IMAGE.float(), **kwargs)

    assert out.dtype == torch.uint8
    # the uint8 output truncates the float result
    torch.testing.assert_close(out.float(), ref, rtol=0, atol=1.0)
