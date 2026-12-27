import numpy as np
import pytest
import torch

from equilib import Equi2Pers, Pers2Equi, equi2pers, pers2equi

IMAGE = torch.arange(32 * 64, dtype=torch.float64).reshape(1, 32, 64) / 2048
ROTATION = {"roll": 0.17, "pitch": -0.21, "yaw": 0.32}
# torch.matmul can take another path when an input requires grad, so tensor and
# float fields of view can differ by rounding, depending on the CPU
ATOL = 1e-12


@pytest.mark.parametrize("z_down", [False, True])
def test_equi2pers_trainable_fov(z_down):
    images = torch.stack((IMAGE, IMAGE.flip(-1)))
    rots = [ROTATION, {"roll": -0.1, "pitch": 0.24, "yaw": -0.4}]
    fov = torch.tensor(58.0, dtype=torch.float64, requires_grad=True)

    def render(fov_x):
        return equi2pers(
            images, rots, height=3, width=4, fov_x=fov_x, z_down=z_down
        )

    output = render(fov)
    torch.testing.assert_close(output, render(58.0), rtol=0, atol=ATOL)
    (gradient,) = torch.autograd.grad(output.square().sum(), fov)
    assert gradient.isfinite() and abs(gradient) > 1e-8
    assert torch.autograd.gradcheck(render, (fov,))


def test_trainable_fov_updates_on_repeated_class_calls():
    fov = torch.nn.Parameter(torch.tensor(58.0, dtype=torch.float64))
    render = Equi2Pers(height=3, width=4, fov_x=fov)
    optimizer = torch.optim.SGD([fov], lr=200)
    target = equi2pers(IMAGE, ROTATION, height=3, width=4, fov_x=66.0)

    initial = render(IMAGE, ROTATION).detach()
    for _ in range(2):
        optimizer.zero_grad()
        output = render(IMAGE, ROTATION)
        expected = equi2pers(
            IMAGE, ROTATION, height=3, width=4, fov_x=fov.item()
        )
        torch.testing.assert_close(output, expected, rtol=0, atol=ATOL)
        (output - target).square().sum().backward()
        optimizer.step()

    with torch.no_grad():
        output = render(IMAGE, ROTATION)
    assert not torch.equal(initial, output)
    assert (output - target).square().sum() < (initial - target).square().sum()

    scalar = Equi2Pers(height=3, width=4, fov_x=fov.item())
    np.testing.assert_array_equal(
        render.get_bounding_fov(IMAGE, ROTATION),
        scalar.get_bounding_fov(IMAGE, ROTATION),
    )


def test_pers2equi_tensor_fov_tracks_changes_and_gradients():
    image = torch.arange(7 * 8, dtype=torch.float64).reshape(1, 7, 8) / 56
    fov = torch.tensor(75.0, dtype=torch.float64, requires_grad=True)
    render = Pers2Equi(height=12, width=24, clip_output=False)

    for _ in range(2):
        output = render(image, ROTATION, fov)
        expected = pers2equi(
            image,
            ROTATION,
            height=12,
            width=24,
            fov_x=fov.item(),
            clip_output=False,
        )
        torch.testing.assert_close(output, expected, rtol=0, atol=ATOL)
        (gradient,) = torch.autograd.grad(output.square().sum(), fov)
        assert gradient.isfinite() and abs(gradient) > 1e-8
        with torch.no_grad():
            fov.add_(1)
