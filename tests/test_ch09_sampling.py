"""第9回の数値検証。実行には PyTorch、NumPy、Matplotlib が必要。"""

from pathlib import Path
from runpy import run_path

import pytest

torch = pytest.importorskip("torch")
SNIPPETS = Path(__file__).resolve().parents[1] / "snippets" / "series"


@pytest.mark.parametrize("eta", [0.0, 1.0])
@pytest.mark.parametrize("steps", [1, 50, 1000])
def test_ddim_recovers_clean_data(steps, eta):
    ddim = run_path(str(SNIPPETS / "09_ddim_sampler.py"))
    schedule = ddim["DiffusionSchedule"](1000)
    target = torch.tensor([[0.0, 1.0], [-0.25, 0.5]])
    indices = []

    def exact_noise(x, t):
        indices.append(t[0].item())
        alpha = schedule.alphas_cumprod[t, None]
        return (x - alpha.sqrt() * target) / (1 - alpha).sqrt()

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        result = ddim["ddim_sample"](exact_noise, schedule, target.shape, steps=steps, eta=eta)

    # 1ステップでは小さい sqrt(alpha) で割るため float32 の丸め誤差を許容する。
    torch.testing.assert_close(result, target, atol=5e-5, rtol=0)
    assert len(indices) == steps
    assert indices[0] == 999 and indices[-1] >= 0
    assert all(a > b for a, b in zip(indices, indices[1:], strict=False))


def test_spherical_trajectory_stays_on_unit_sphere():
    pytest.importorskip("numpy")
    pytest.importorskip("matplotlib.pyplot")
    sphere = run_path(str(SNIPPETS / "09_spherical_diffusion.py"))
    x = torch.tensor([[0.0, 0.0, 1.0]]).repeat(64, 1)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        path = sphere["spherical_forward_process"](x, timesteps=100, dt=0.1)
    assert path.shape == (101, 64, 3)
    torch.testing.assert_close(path[0], x)
    torch.testing.assert_close(path.norm(dim=-1), torch.ones(101, 64), atol=1e-6, rtol=0)


@pytest.mark.parametrize("steps", [0, 1001])
def test_ddim_invalid_steps(steps):
    ddim = run_path(str(SNIPPETS / "09_ddim_sampler.py"))
    with pytest.raises(ValueError, match="steps"):
        ddim["ddim_sample"](None, ddim["DiffusionSchedule"](1000), (1, 2), steps=steps)


def test_mixture_score_matches_log_density_derivative():
    pytest.importorskip("numpy")
    pytest.importorskip("matplotlib.pyplot")
    scores = run_path(str(SNIPPETS / "09_score_visualization.py"))
    x = torch.tensor([[-3.0], [-1.0], [0.0], [1.0], [3.0]])
    means = torch.tensor([[-2.0], [2.0]])
    actual = scores["mixture_score"](x, means, torch.ones(2), torch.tensor([0.5, 0.5]))
    # p(x) は exp(-x²/2) cosh(2x) に比例する。
    torch.testing.assert_close(actual, 2 * torch.tanh(2 * x) - x)
