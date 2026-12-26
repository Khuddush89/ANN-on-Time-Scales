"""Delta-derivative backpropagation neural solver and classical time-scale baselines."""
from __future__ import annotations
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(1)


class TimeScaleMLP(nn.Module):
    """Multi-output feedforward neural network with topology-aware time-scale embedding.

    For a hybrid time scale T = union_{k=0}^{M-1} [a_k, b_k], the embedding maps
    t -> (t_norm, k_norm(t)), where k(t) is the connected-component index.
    Because k(t) is piecewise constant on each continuous subinterval, its
    derivative with respect to t vanishes identically at all right-dense points,
    while jumping cleanly across right-scattered gaps (b_k, a_{k+1}) without
    imposing artificial C^infinity smoothness across regions outside T.
    """

    def __init__(
        self,
        out_dim: int = 1,
        hidden_dims: Tuple[int, ...] = (32, 32),
        t_min: float = 0.0,
        t_max: float = 1.0,
        intervals: Optional[List[Tuple[float, float]]] = None,
        activation: str = "tanh",
    ):
        super().__init__()
        self.out_dim = out_dim
        self.t_min = float(t_min)
        self.t_max = float(t_max)
        self.t_span = max(self.t_max - self.t_min, 1e-12)
        self.intervals = intervals if (intervals and len(intervals) > 1) else None
        in_dim = 2 if self.intervals is not None else 1

        act_cls = {"tanh": nn.Tanh, "silu": nn.SiLU, "sigmoid": nn.Sigmoid}[activation]
        layers: List[nn.Module] = []
        d = in_dim
        for h in hidden_dims:
            layers.append(nn.Linear(d, h))
            layers.append(act_cls())
            d = h
        layers.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def _embed(self, t: torch.Tensor) -> torch.Tensor:
        t_norm = 2.0 * (t - self.t_min) / self.t_span - 1.0
        if self.intervals is None:
            return t_norm
        with torch.no_grad():
            k_idx = torch.zeros_like(t)
            n_int = len(self.intervals)
            for idx, (a, b) in enumerate(self.intervals):
                mask = (t >= a - 1e-9) & (t <= b + 1e-9)
                k_idx = torch.where(mask, torch.full_like(t, float(idx)), k_idx)
            k_norm = 2.0 * k_idx / max(n_int - 1, 1) - 1.0
        return torch.cat([t_norm, k_norm], dim=1)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.net(self._embed(t))

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def compute_delta_derivative(
    trial_fn: Callable[[torch.Tensor], torch.Tensor],
    t_dense: torch.Tensor,
    t_scat: torch.Tensor,
    sigma_scat: torch.Tensor,
    mu_scat: torch.Tensor,
) -> Tuple[Optional[Tuple[torch.Tensor, torch.Tensor]], Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
    """Compute exact delta derivatives on both right-dense and right-scattered nodes."""
    dense_pair = None
    if t_dense.numel() > 0:
        td = t_dense.detach().clone().requires_grad_(True)
        yd = trial_fn(td)
        out_dim = yd.shape[1]
        dy_list = []
        for j in range(out_dim):
            grad_j = torch.autograd.grad(
                yd[:, j].sum(), td, create_graph=True, retain_graph=True
            )[0]
            dy_list.append(grad_j)
        yd_delta = torch.cat(dy_list, dim=1)
        dense_pair = (yd, yd_delta)

    scat_triple = None
    if t_scat.numel() > 0:
        ys = trial_fn(t_scat)
        ys_sig = trial_fn(sigma_scat)
        ys_delta = (ys_sig - ys) / mu_scat
        scat_triple = (ys, ys_sig, ys_delta)

    return dense_pair, scat_triple


@dataclass
class TrainResult:
    strategy: str
    adam_epochs: int
    lbfgs_iters: int
    lbfgs_evals: int
    switch_epoch: Optional[int]
    final_loss: float
    cpu_time_sec: float
    wall_time_sec: float
    loss_history: List[float] = field(default_factory=list)
    grad_norm_history: List[float] = field(default_factory=list)


class HybridTrainer:
    """Two-stage Adam -> L-BFGS trainer with adaptive quantitative switching criterion."""

    def __init__(
        self,
        model: nn.Module,
        loss_fn: Callable[[], torch.Tensor],
        adam_lr: float = 1e-2,
        lbfgs_lr: float = 1.0,
        lbfgs_max_iter: int = 300,
        lbfgs_tol_grad: float = 1e-12,
        lbfgs_tol_change: float = 1e-14,
    ):
        self.model = model
        self.loss_fn = loss_fn
        self.adam_lr = adam_lr
        self.lbfgs_lr = lbfgs_lr
        self.lbfgs_max_iter = lbfgs_max_iter
        self.lbfgs_tol_grad = lbfgs_tol_grad
        self.lbfgs_tol_change = lbfgs_tol_change

    def _grad_norm(self) -> float:
        total = 0.0
        for p in self.model.parameters():
            if p.grad is not None:
                total += float(p.grad.detach().pow(2).sum().item())
        return float(np.sqrt(total))

    def train(
        self,
        strategy: str = "adaptive",
        max_adam_epochs: int = 2000,
        fixed_switch_epoch: int = 500,
        min_adam_epochs: int = 150,
        window: int = 100,
        tau_rel: float = 5e-3,
        tau_grad: float = 0.05,
        loss_tol: float = 1e-13,
    ) -> TrainResult:
        t_cpu0 = time.process_time()
        t_wall0 = time.perf_counter()

        loss_hist: List[float] = []
        gnorm_hist: List[float] = []
        adam_epochs = 0
        switch_epoch: Optional[int] = None

        if strategy in ("adam", "fixed", "adaptive"):
            opt_adam = torch.optim.Adam(self.model.parameters(), lr=self.adam_lr)
            adam_cap = fixed_switch_epoch if strategy == "fixed" else max_adam_epochs
            g0: Optional[float] = None

            for ep in range(1, adam_cap + 1):
                opt_adam.zero_grad()
                loss = self.loss_fn()
                loss.backward()
                gnorm = self._grad_norm()
                if g0 is None:
                    g0 = max(gnorm, 1e-12)
                opt_adam.step()

                lval = float(loss.detach().item())
                loss_hist.append(lval)
                gnorm_hist.append(gnorm)
                adam_epochs = ep

                if lval < loss_tol:
                    if strategy != "adam":
                        switch_epoch = ep
                    break

                if strategy == "adaptive" and ep >= max(min_adam_epochs, 2 * window):
                    prev_mean = float(np.mean(loss_hist[-2 * window : -window]))
                    curr_mean = float(np.mean(loss_hist[-window:]))
                    rel_drop = abs(prev_mean - curr_mean) / max(prev_mean, 1e-15)
                    if rel_drop < tau_rel and (gnorm / g0) < tau_grad:
                        switch_epoch = ep
                        break

            if strategy in ("fixed", "adaptive") and switch_epoch is None:
                switch_epoch = adam_epochs

        lbfgs_iters = 0
        lbfgs_evals = 0
        if strategy in ("lbfgs", "fixed", "adaptive"):
            opt_lbfgs = torch.optim.LBFGS(
                self.model.parameters(),
                lr=self.lbfgs_lr,
                max_iter=self.lbfgs_max_iter,
                max_eval=self.lbfgs_max_iter * 2,
                tolerance_grad=self.lbfgs_tol_grad,
                tolerance_change=self.lbfgs_tol_change,
                history_size=50,
                line_search_fn="strong_wolfe",
            )

            eval_counter = [0]

            def closure():
                opt_lbfgs.zero_grad()
                loss = self.loss_fn()
                loss.backward()
                eval_counter[0] += 1
                lval = float(loss.detach().item())
                loss_hist.append(lval)
                gnorm_hist.append(self._grad_norm())
                return loss

            opt_lbfgs.step(closure)
            state = opt_lbfgs.state[opt_lbfgs._params[0]]
            lbfgs_iters = int(state.get("n_iter", 0))
            lbfgs_evals = int(eval_counter[0])

        final_loss = float(self.loss_fn().detach().item())
        cpu_t = time.process_time() - t_cpu0
        wall_t = time.perf_counter() - t_wall0

        return TrainResult(
            strategy=strategy,
            adam_epochs=adam_epochs,
            lbfgs_iters=lbfgs_iters,
            lbfgs_evals=lbfgs_evals,
            switch_epoch=switch_epoch,
            final_loss=final_loss,
            cpu_time_sec=cpu_t,
            wall_time_sec=wall_t,
            loss_history=loss_hist,
            grad_norm_history=gnorm_hist,
        )


def ts_euler_ivp(
    f_rhs: Callable[[float, np.ndarray], np.ndarray],
    y0: np.ndarray,
    intervals: List[Tuple[float, float]],
    h: float,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Classical Explicit Time-Scale Euler method on a hybrid time scale."""
    t0 = time.process_time()
    y = np.array(y0, dtype=float).copy()
    ts_out, ys_out = [], []
    for idx, (a, b) in enumerate(intervals):
        n_steps = max(1, int(round((b - a) / h)))
        dt = (b - a) / n_steps
        t_cur = a
        ts_out.append(t_cur)
        ys_out.append(y.copy())
        for _ in range(n_steps):
            y = y + dt * np.asarray(f_rhs(t_cur, y), dtype=float)
            t_cur += dt
            ts_out.append(t_cur)
            ys_out.append(y.copy())
        if idx + 1 < len(intervals):
            mu = intervals[idx + 1][0] - b
            y = y + mu * np.asarray(f_rhs(b, y), dtype=float)
    return np.array(ts_out), np.array(ys_out), time.process_time() - t0


def ts_rk4_hybrid_ivp(
    f_rhs: Callable[[float, np.ndarray], np.ndarray],
    y0: np.ndarray,
    intervals: List[Tuple[float, float]],
    h: float,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Classical RK4 on dense intervals coupled with exact delta-jump at scattered endpoints."""
    t0 = time.process_time()
    y = np.array(y0, dtype=float).copy()
    ts_out, ys_out = [], []
    for idx, (a, b) in enumerate(intervals):
        n_steps = max(1, int(round((b - a) / h)))
        dt = (b - a) / n_steps
        t_cur = a
        ts_out.append(t_cur)
        ys_out.append(y.copy())
        for _ in range(n_steps):
            k1 = np.asarray(f_rhs(t_cur, y), dtype=float)
            k2 = np.asarray(f_rhs(t_cur + 0.5 * dt, y + 0.5 * dt * k1), dtype=float)
            k3 = np.asarray(f_rhs(t_cur + 0.5 * dt, y + 0.5 * dt * k2), dtype=float)
            k4 = np.asarray(f_rhs(t_cur + dt, y + dt * k3), dtype=float)
            y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            t_cur += dt
            ts_out.append(t_cur)
            ys_out.append(y.copy())
        if idx + 1 < len(intervals):
            mu = intervals[idx + 1][0] - b
            y = y + mu * np.asarray(f_rhs(b, y), dtype=float)
    return np.array(ts_out), np.array(ys_out), time.process_time() - t0
