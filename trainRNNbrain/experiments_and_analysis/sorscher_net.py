"""The path-integration network of Sorscher et al. (NeurIPS 2019; Neuron 2023), ported for the DoG-target test.

Port of github.com/ganguli-lab/grid-pattern-formation at 401dd6b (PyTorch: `model.py`, `place_cells.py`,
`trajectory_generator.py`). Rules: docs/project_trajectory/ entry `rules-sorscher-dog-target`.

Differences from the original code, all deliberate:
- The forward pass is written out (h_t = relu(v_t W_ih^T + h_{t-1} W_hh^T [+ noise])) instead of calling
  `torch.nn.RNN`, so that condition D can add noise inside the nonlinearity. `self_check()` shows the two agree.
- Place-cell centres come from their own `RandomState(0)` (the same numbers as the original `np.random.seed(0)`),
  and trajectories from a `RandomState(seed)`. The original reseeds numpy's global generator with 0 when it
  builds the place cells, so every run of the original sees the same trajectories.
- The loss uses `log_softmax` where the original uses `log(softmax)`: equal wherever the original is finite.

The network is held as four matrices in the layout of the published (Keras) weights, so the same code reads the
published network and the networks trained here: enc (Np, N), inp (2, N), rec (N, N), dec (N, Np), with
h0 = p0 @ enc, h_t = relu(v_t @ inp + h_{t-1} @ rec), place-cell logits = h @ dec.

Active units: the paper's M04 rule, as in the scout report verify-published-net, section 10.
"""
import numpy as np
import torch

DT = 0.02             # s per step (trajectory_generator.py)
TURN_SIGMA = 5.76 * 2  # rad/s, std of the rotation velocity
SPEED_B = 0.13 * 2 * np.pi  # m/s, Rayleigh scale of the forward speed
BORDER = 0.03         # m, wall-avoidance region


def place_centres(Np, box):
    """Place-cell centres as the original draws them (numpy seed 0, x then y, uniform over the box).

    Args:
        Np: int, number of place cells.
        box: float, box width = height (m).
    Returns:
        np.ndarray (Np, 2), float64 centres in m.
    """
    rs = np.random.RandomState(0)
    usx = rs.uniform(-box / 2, box / 2, (Np,))
    usy = rs.uniform(-box / 2, box / 2, (Np,))
    return np.vstack([usx, usy]).T


def place_code(pos, centres, sigma, surround_scale, dog):
    """Target place-cell code at given positions (place_cells.get_activation, non-periodic).

    Args:
        pos: torch.Tensor (..., 2), positions in m.
        centres: torch.Tensor (Np, 2), centres in m, same device.
        sigma: float, centre width (m).
        surround_scale: float, ratio of surround to centre variance (DoG only).
        dog: bool, difference of Gaussians (True) or plain softmax Gaussian (False).
    Returns:
        torch.Tensor (..., Np) float32, each row sums to 1.
    """
    d2 = ((pos[..., None, :] - centres).float() ** 2).sum(-1)
    out = torch.softmax(-d2 / (2 * sigma ** 2), dim=-1)
    if dog:
        out = out - torch.softmax(-d2 / (2 * surround_scale * sigma ** 2), dim=-1)
        out = out + torch.abs(out.min(-1, keepdim=True).values)
        out = out / out.sum(-1, keepdim=True)
    return out


def _avoid_wall(position, hd, box):
    """Wall-avoidance turn of trajectory_generator.avoid_wall.

    Args:
        position: np.ndarray (B, 2), m.  hd: np.ndarray (B,), head direction (rad).  box: float, m.
    Returns:
        (is_near_wall bool (B,), turn_angle float (B,) in rad).
    """
    x, y = position[:, 0], position[:, 1]
    dists = [box / 2 - x, box / 2 - y, box / 2 + x, box / 2 + y]
    d_wall = np.min(dists, axis=0)
    theta = (np.arange(4) * np.pi / 2)[np.argmin(dists, axis=0)]
    a_wall = np.mod(np.mod(hd, 2 * np.pi) - theta + np.pi, 2 * np.pi) - np.pi
    near = (d_wall < BORDER) * (np.abs(a_wall) < np.pi / 2)
    turn = np.zeros_like(hd)
    turn[near] = np.sign(a_wall[near]) * (np.pi / 2 - np.abs(a_wall[near]))
    return near, turn


def trajectories(rs, batch, T, box):
    """One batch of random walks in the box (trajectory_generator.generate_trajectory + get_generator).

    Args:
        rs: np.random.RandomState, source of all draws.
        batch: int, trials.  T: int, steps.  box: float, box width (m).
    Returns:
        v: np.ndarray (T, batch, 2) float32, displacement per step (m);
        pos: np.ndarray (T, batch, 2) float32, position after each step (m);
        p0: np.ndarray (batch, 2) float32, start position (m).
    """
    position = np.zeros([batch, T + 2, 2])
    head_dir = np.zeros([batch, T + 2])
    position[:, 0, 0] = rs.uniform(-box / 2, box / 2, batch)
    position[:, 0, 1] = rs.uniform(-box / 2, box / 2, batch)
    head_dir[:, 0] = rs.uniform(0, 2 * np.pi, batch)
    velocity = np.zeros([batch, T + 2])
    random_turn = rs.normal(0, TURN_SIGMA, [batch, T + 1])
    random_vel = rs.rayleigh(SPEED_B, [batch, T + 1])
    rs.normal(0, SPEED_B * np.pi / 2, batch)  # drawn and unused in the original; kept so the stream matches
    for t in range(T + 1):
        v = random_vel[:, t]
        near, turn = _avoid_wall(position[:, t], head_dir[:, t], box)
        v[near] *= 0.25
        turn = turn + DT * random_turn[:, t]
        velocity[:, t] = v * DT
        position[:, t + 1] = position[:, t] + velocity[:, t, None] * np.stack(
            [np.cos(head_dir[:, t]), np.sin(head_dir[:, t])], axis=-1)
        head_dir[:, t + 1] = head_dir[:, t] + turn
    head_dir = np.mod(head_dir + np.pi, 2 * np.pi) - np.pi
    ego_v, target_hd = velocity[:, 1:-1], head_dir[:, 1:-1]
    v = np.stack([ego_v * np.cos(target_hd), ego_v * np.sin(target_hd)], -1).transpose(1, 0, 2)
    pos = position[:, 2:].transpose(1, 0, 2)
    return v.astype(np.float32), pos.astype(np.float32), position[:, 1].astype(np.float32)


def batch_tensors(rs, batch, T, box, centres, sigma, surround_scale, dog, device):
    """A training or evaluation batch on `device`: inputs, start place code, target code, positions.

    Args:
        rs, batch, T, box: as `trajectories`.  centres: torch.Tensor (Np, 2).  sigma, surround_scale, dog: as
            `place_code`.  device: torch device.
    Returns:
        dict with v (T, B, 2), p0 (B, Np) start code, y (T, B, Np) target code, pos (T, B, 2); float32 tensors.
    """
    v, pos, p0 = trajectories(rs, batch, T, box)
    pos = torch.tensor(pos, device=device)
    return dict(v=torch.tensor(v, device=device), pos=pos,
                p0=place_code(torch.tensor(p0, device=device), centres, sigma, surround_scale, dog),
                y=place_code(pos, centres, sigma, surround_scale, dog))


def rates(W, v, p0, noise_sigma=0.0, gen=None):
    """Rates of the network over a batch.

    Args:
        W: dict of torch.Tensor enc (Np, N), inp (2, N), rec (N, N).
        v: torch.Tensor (T, B, 2), inputs.  p0: torch.Tensor (B, Np), start place code.
        noise_sigma: float, std of Gaussian noise added to every unit's net input at every step (0 = noise-free).
        gen: torch.Generator for the noise (required if noise_sigma > 0).
    Returns:
        torch.Tensor (T, B, N), rates after each step. The initial state p0 @ enc is not included and not rectified.
    """
    h = p0 @ W["enc"]
    out = []
    for t in range(v.shape[0]):
        a = v[t] @ W["inp"] + h @ W["rec"]
        if noise_sigma > 0:
            a = a + noise_sigma * torch.randn(a.shape, generator=gen, device=a.device)
        h = torch.relu(a)
        out.append(h)
    return torch.stack(out)


def participation(r):
    """M04 participation of each unit: std of its rate plus the 90th percentile of |rate|, pooled.

    Args:
        r: np.ndarray (trials, steps, units) or (steps, trials, units), noise-free rates.
    Returns:
        np.ndarray (units,).
    """
    a = r.reshape(-1, r.shape[-1])
    return a.std(0) + np.quantile(abs(a), 0.9, axis=0)


def active(p, f=0.05):
    """M04 active mask: participation at least f times the network's 95th percentile of participation.

    Args:
        p: np.ndarray (units,), participation.  f: float, factor (paper: 0.05).
    Returns:
        np.ndarray (units,) bool.
    """
    return p >= f * np.quantile(p, 0.95)


def decode_err_cm(logits, pos, centres):
    """Decoding error: distance from the true position to the mean centre of the 3 largest outputs.

    Args:
        logits: torch.Tensor (T, B, Np).  pos: torch.Tensor (T, B, 2).  centres: torch.Tensor (Np, 2).
    Returns:
        float, mean error over steps and trials, in cm.
    """
    pred = centres[torch.topk(logits, k=3).indices].mean(-2).float()
    return 100 * float(torch.sqrt(((pos - pred) ** 2).sum(-1)).mean())


def torch_layout(model):
    """The four matrices of a model built like the original `RNN` class, in the published (Keras) layout.

    Args:
        model: torch.nn.Module with encoder (Linear Np->N), RNN (nn.RNN 2->N), decoder (Linear N->Np), no biases.
    Returns:
        dict enc (Np, N), inp (2, N), rec (N, N), dec (N, Np); views that share storage and gradients with the model.
    """
    return dict(enc=model.encoder.weight.T, inp=model.RNN.weight_ih_l0.T,
                rec=model.RNN.weight_hh_l0.T, dec=model.decoder.weight.T)


class SorscherRNN(torch.nn.Module):
    """The original `RNN` class's parameters (same modules, so the same PyTorch default initialisation)."""

    def __init__(self, Np, Ng):
        """Build encoder, recurrent and decoder weights.

        Args:
            Np: int, place cells (outputs).  Ng: int, recurrent units.
        """
        super().__init__()
        self.encoder = torch.nn.Linear(Np, Ng, bias=False)
        self.RNN = torch.nn.RNN(input_size=2, hidden_size=Ng, nonlinearity="relu", bias=False)
        self.decoder = torch.nn.Linear(Ng, Np, bias=False)


def self_check():
    """Assert that the written-out forward pass equals torch.nn.RNN, and the M04 rule on a toy case."""
    torch.manual_seed(0)
    m = SorscherRNN(16, 64)
    rs = np.random.RandomState(1)
    c = torch.tensor(place_centres(16, 2.2))
    b = batch_tensors(rs, 5, 7, 2.2, c, 0.12, 2, True, "cpu")
    ref, _ = m.RNN(b["v"], m.encoder(b["p0"])[None])
    mine = rates(torch_layout(m), b["v"], b["p0"])
    assert torch.allclose(ref, mine, atol=1e-6), float((ref - mine).abs().max())
    assert torch.allclose(b["y"].sum(-1), torch.ones(7, 5)), "place code rows must sum to 1"
    r = np.zeros((2, 3, 4)); r[:, :, 0] = 1.0; r[0, 0, 1] = 1.0
    assert active(participation(r)).tolist() == [True, True, False, False]
    print("sorscher_net self-check passed")


if __name__ == "__main__":
    self_check()
