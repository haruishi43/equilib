import pytest
import torch
from equilib import equi2pers


@pytest.mark.parametrize("z_down", [False, True])
def test_equi2pers_trainable_rotation(z_down):
    image = torch.arange(32 * 64, dtype=torch.float64).reshape(1, 32, 64) / 2048
    values = (0.17, -0.21, 0.32)
    angles = tuple(
        torch.tensor(value, dtype=torch.float64, requires_grad=True)
        for value in values
    )

    def render(roll, pitch, yaw):
        return equi2pers(
            image,
            {"roll": roll, "pitch": pitch, "yaw": yaw},
            height=3,
            width=4,
            fov_x=58.0,
            z_down=z_down,
            mode="bilinear",
            backend="native",
            clip_output=False,
        )

    output = render(*angles)
    torch.testing.assert_close(output, render(*values))
    gradients = torch.autograd.grad(output.square().sum(), angles)
    assert all(
        gradient.isfinite() and abs(gradient) > 1e-8 for gradient in gradients
    )
    assert torch.autograd.gradcheck(render, angles)
