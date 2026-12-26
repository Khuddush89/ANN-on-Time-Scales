"""Time-scale domain representations and collocation grid builders."""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple
import numpy as np
import torch


@dataclass
class TimeScaleGrid:
    """Collocation representation of a compact time-scale domain [a, b]_T.

    Separates right-dense nodes (mu = 0, where the delta derivative reduces to
    the ordinary derivative via reverse-mode AD) from right-scattered nodes
    (mu > 0, where the delta derivative is a non-local two-point forward
    difference quotient linking t and sigma(t)).
    """
    name: str
    t_all: np.ndarray            # All ordered evaluation nodes (including endpoint b)
    t_dense: np.ndarray          # Right-dense collocation points (mu = 0)
    w_dense: np.ndarray          # Quadrature weights for right-dense points
    t_scat: np.ndarray           # Right-scattered points (mu > 0)
    sigma_scat: np.ndarray       # Forward-jump targets sigma(t) for right-scattered points
    mu_scat: np.ndarray          # Graininess mu(t) = sigma(t) - t > 0
    w_scat: np.ndarray           # Quadrature weights (equals mu_scat for delta-integral)
    intervals: List[Tuple[float, float]]  # Continuous subintervals (empty for discrete scales)
    t_min: float
    t_max: float
    mesh_h: float                # Characteristic dense mesh step size (0.0 if purely scattered)

    def summary(self) -> dict:
        mu_pos = self.mu_scat
        return {
            "name": self.name,
            "n_total": int(len(self.t_all)),
            "n_dense": int(len(self.t_dense)),
            "n_scattered": int(len(self.t_scat)),
            "t_min": float(self.t_min),
            "t_max": float(self.t_max),
            "mesh_h": float(self.mesh_h),
            "mu_min": float(mu_pos.min()) if len(mu_pos) else 0.0,
            "mu_max": float(mu_pos.max()) if len(mu_pos) else 0.0,
            "mu_mean": float(mu_pos.mean()) if len(mu_pos) else 0.0,
        }

    def to_tensors(self, dtype=torch.float64):
        t_d = torch.tensor(self.t_dense, dtype=dtype).reshape(-1, 1)
        w_d = torch.tensor(self.w_dense, dtype=dtype).reshape(-1, 1)
        t_s = torch.tensor(self.t_scat, dtype=dtype).reshape(-1, 1)
        sig_s = torch.tensor(self.sigma_scat, dtype=dtype).reshape(-1, 1)
        mu_s = torch.tensor(self.mu_scat, dtype=dtype).reshape(-1, 1)
        w_s = torch.tensor(self.w_scat, dtype=dtype).reshape(-1, 1)
        return t_d, w_d, t_s, sig_s, mu_s, w_s


def make_hybrid_grid(
    intervals: List[Tuple[float, float]],
    n_per_interval: int = 40,
    name: str = "hybrid",
) -> TimeScaleGrid:
    """Build a collocation grid on T = union_k [a_k, b_k] with gaps a_{k+1} > b_k."""
    t_all_list = []
    t_dense_list = []
    w_dense_list = []
    t_scat_list = []
    sig_scat_list = []
    hs = []

    for idx, (a, b) in enumerate(intervals):
        pts = np.linspace(a, b, n_per_interval + 1)
        h = (b - a) / n_per_interval
        hs.append(h)
        t_all_list.append(pts)
        # Right-dense points on [a, b): all points except the right endpoint b
        # Use composite trapezoidal/midpoint weights summing to (b - a)
        dense_pts = pts[:-1]
        w = np.full(len(dense_pts), h)
        t_dense_list.append(dense_pts)
        w_dense_list.append(w)
        # If there is a subsequent interval, b is right-scattered with sigma(b) = a_{k+1}
        if idx + 1 < len(intervals):
            next_a = intervals[idx + 1][0]
            if next_a > b:
                t_scat_list.append(b)
                sig_scat_list.append(next_a)

    t_all = np.concatenate(t_all_list)
    t_dense = np.concatenate(t_dense_list) if t_dense_list else np.array([], dtype=float)
    w_dense = np.concatenate(w_dense_list) if w_dense_list else np.array([], dtype=float)
    t_scat = np.array(t_scat_list, dtype=float)
    sigma_scat = np.array(sig_scat_list, dtype=float)
    mu_scat = sigma_scat - t_scat
    w_scat = mu_scat.copy()

    return TimeScaleGrid(
        name=name,
        t_all=t_all,
        t_dense=t_dense,
        w_dense=w_dense,
        t_scat=t_scat,
        sigma_scat=sigma_scat,
        mu_scat=mu_scat,
        w_scat=w_scat,
        intervals=intervals,
        t_min=float(intervals[0][0]),
        t_max=float(intervals[-1][1]),
        mesh_h=float(np.mean(hs)) if hs else 0.0,
    )


def make_quantum_grid(q: float, n_steps: int, t0: float = 1.0, name: str | None = None) -> TimeScaleGrid:
    """Build the quantum (geometric) time scale T_q = {t0 * q^k : k = 0, ..., n_steps}."""
    nodes = np.array([t0 * (q ** k) for k in range(n_steps + 1)], dtype=float)
    t_scat = nodes[:-1]
    sigma_scat = nodes[1:]
    mu_scat = sigma_scat - t_scat
    return TimeScaleGrid(
        name=name or f"quantum_q{q:.2f}",
        t_all=nodes,
        t_dense=np.array([], dtype=float),
        w_dense=np.array([], dtype=float),
        t_scat=t_scat,
        sigma_scat=sigma_scat,
        mu_scat=mu_scat,
        w_scat=mu_scat.copy(),
        intervals=[],
        t_min=float(nodes[0]),
        t_max=float(nodes[-1]),
        mesh_h=0.0,
    )


def make_harmonic_grid(n_max: int = 11) -> TimeScaleGrid:
    """Build the finite harmonic time scale H_n = sum_{k=1}^n 1/k, n = 1, ..., n_max."""
    nodes = np.cumsum([1.0 / k for k in range(1, n_max + 1)])
    t_scat = nodes[:-1]
    sigma_scat = nodes[1:]
    mu_scat = sigma_scat - t_scat
    return TimeScaleGrid(
        name=f"harmonic_N{n_max}",
        t_all=nodes,
        t_dense=np.array([], dtype=float),
        w_dense=np.array([], dtype=float),
        t_scat=t_scat,
        sigma_scat=sigma_scat,
        mu_scat=mu_scat,
        w_scat=mu_scat.copy(),
        intervals=[],
        t_min=float(nodes[0]),
        t_max=float(nodes[-1]),
        mesh_h=0.0,
    )
