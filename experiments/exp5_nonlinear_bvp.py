"""Experiment 5: Second-Order Nonlinear Two-Point BVP on a Hybrid Time Scale.
Solves y^{Delta Delta}(t) - y(t)^2 = f(t) on T_BVP = [0, 0.4] U [0.6, 1.0]
with y(0) = 1.0, y(1) = 0.5, rewritten as a coupled 2D first-order delta system:
  u1^Delta = u2,  u2^Delta = u1^2 + f(t),  u1(0) = 1.0,  u1(1) = 0.5.
Compares global hard-constraint TS-ANN (no shooting needed) against Newton-FD."""
import json
import os
import time
import numpy as np
import torch
from scipy.optimize import root

from ts_ann.timescales import make_hybrid_grid
from ts_ann.solver import TimeScaleMLP, HybridTrainer, compute_delta_derivative

torch.set_default_dtype(torch.float64)
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def forcing_np(t):
    return np.sin(np.pi * t) - 0.5


def forcing_torch(t):
    return torch.sin(np.pi * t) - 0.5


def solve_bvp_newton_fd(intervals, alpha=1.0, beta=0.5, n_per_interval=40):
    """Coupled first-order finite-difference + Newton-Raphson solver on hybrid T_BVP.

    Unknowns: u1[0..M-1] (with u1[0]=alpha, u1[-1]=beta fixed) and u2[0..M-1].
    On each dense sub-interval [t_i, t_{i+1}] with step h:
      (u1[i+1]-u1[i])/h - 0.5*(u2[i]+u2[i+1]) = 0  (trapezoidal / 2nd-order accurate)
      (u2[i+1]-u2[i])/h - 0.5*(u1[i]^2+f_i + u1[i+1]^2+f_{i+1}) = 0
    Across the right-scattered gap (b_0 -> a_1, mu = a_1 - b_0):
      (u1[k+1]-u1[k])/mu - u2[k] = 0
      (u2[k+1]-u2[k])/mu - (u1[k]^2 + f_k) = 0
    """
    t0 = time.process_time()
    pts_list = []
    is_gap = []
    for idx, (a, b) in enumerate(intervals):
        pts = np.linspace(a, b, n_per_interval + 1)
        pts_list.append(pts)
        is_gap.extend([False] * n_per_interval)
        if idx + 1 < len(intervals):
            is_gap.append(True)
    t_all = np.concatenate(pts_list)
    M = len(t_all)
    f_vals = forcing_np(t_all)

    # Unknown vector z: u1_inner (M-2) + u2 (M) => 2M - 2 unknowns, 2*(M-1) equations!
    def residual(z):
        u1 = np.empty(M, dtype=float)
        u1[0] = alpha
        u1[-1] = beta
        u1[1:-1] = z[: M - 2]
        u2 = z[M - 2 :]
        res = np.empty(2 * (M - 1), dtype=float)
        for i in range(M - 1):
            dt = t_all[i + 1] - t_all[i]
            if is_gap[i]:
                # Exact forward delta derivative across scattered gap
                res[2 * i] = (u1[i + 1] - u1[i]) / dt - u2[i]
                res[2 * i + 1] = (u2[i + 1] - u2[i]) / dt - (u1[i] ** 2 + f_vals[i])
            else:
                # Second-order trapezoidal rule on continuous subinterval
                res[2 * i] = (u1[i + 1] - u1[i]) / dt - 0.5 * (u2[i] + u2[i + 1])
                res[2 * i + 1] = (u2[i + 1] - u2[i]) / dt - 0.5 * (
                    (u1[i] ** 2 + f_vals[i]) + (u1[i + 1] ** 2 + f_vals[i + 1])
                )
        return res

    z0 = np.zeros(2 * M - 2, dtype=float)
    z0[: M - 2] = np.linspace(alpha, beta, M)[1:-1]
    sol = root(residual, z0, method="hybr", tol=1e-13)
    cpu_t = time.process_time() - t0
    u1 = np.empty(M, dtype=float)
    u1[0], u1[-1] = alpha, beta
    u1[1:-1] = sol.x[: M - 2]
    u2 = sol.x[M - 2 :]
    return t_all, u1, u2, cpu_t, int(sol.nfev), bool(sol.success)


def run_exp5():
    intervals = [(0.0, 0.4), (0.6, 1.0)]
    alpha, beta = 1.0, 0.5

    # High-resolution reference (n_per_interval = 400 => h = 0.001)
    t_ref, u1_ref_fine, u2_ref_fine, cpu_ref, _, ok_ref = solve_bvp_newton_fd(intervals, alpha, beta, n_per_interval=400)
    assert ok_ref, "Reference Newton-FD failed"

    # Evaluate ANN on collocation grid (n_per_interval = 40 => h = 0.01)
    grid = make_hybrid_grid(intervals, n_per_interval=40, name="hybrid_bvp_2nd_order")
    # Subsample exact matching nodes from fine reference (stride = 10)
    u1_ref = np.interp(grid.t_all, t_ref, u1_ref_fine)
    u2_ref = np.interp(grid.t_all, t_ref, u2_ref_fine)

    t_d, w_d, t_s, sig_s, mu_s, w_s = grid.to_tensors()
    t_eval = torch.tensor(grid.t_all, dtype=torch.float64).reshape(-1, 1)
    total_measure = float(w_d.sum().item() + w_s.sum().item())

    torch.manual_seed(42)
    np.random.seed(42)
    model = TimeScaleMLP(out_dim=2, hidden_dims=(32, 32), t_min=0.0, t_max=1.0, intervals=intervals)

    def trial_fn(t):
        out = model(t)
        # Hard-constraint Dirichlet trial function for u1: satisfies u1(0)=alpha, u1(1)=beta identically!
        u1 = (1.0 - t) * alpha + t * beta + t * (1.0 - t) * out[:, 0:1]
        u2 = out[:, 1:2]
        return torch.cat([u1, u2], dim=1)

    def loss_fn():
        dense_pair, scat_triple = compute_delta_derivative(trial_fn, t_d, t_s, sig_s, mu_s)
        ud, ud_del = dense_pair
        res_d1 = ud_del[:, 0:1] - ud[:, 1:2]
        res_d2 = ud_del[:, 1:2] - (ud[:, 0:1].pow(2) + forcing_torch(t_d))

        us, _, us_del = scat_triple
        res_s1 = us_del[:, 0:1] - us[:, 1:2]
        res_s2 = us_del[:, 1:2] - (us[:, 0:1].pow(2) + forcing_torch(t_s))

        loss_d = (w_d * (res_d1.pow(2) + res_d2.pow(2))).sum()
        loss_s = (w_s * (res_s1.pow(2) + res_s2.pow(2))).sum()
        return (loss_d + 20.0 * loss_s) / total_measure

    trainer = HybridTrainer(model, loss_fn, adam_lr=1e-2, lbfgs_max_iter=500)
    res = trainer.train(strategy="adaptive", max_adam_epochs=2000, min_adam_epochs=150, window=100, tau_rel=5e-3, tau_grad=0.05)

    with torch.no_grad():
        u_pred = trial_fn(t_eval).numpy()
    err1 = np.abs(u_pred[:, 0] - u1_ref)
    err2 = np.abs(u_pred[:, 1] - u2_ref)

    ann_metrics = {
        "method": "TS-ANN BVP (2-32-32-2, Hard BC)",
        "params": model.num_parameters(),
        "adam_epochs": res.adam_epochs,
        "lbfgs_iters": res.lbfgs_iters,
        "final_loss": res.final_loss,
        "l_inf_y": float(np.max(err1)),
        "l2_y": float(np.sqrt(np.mean(err1 ** 2))),
        "rel_l2_y": float(np.linalg.norm(err1) / np.linalg.norm(u1_ref)),
        "l_inf_ydelta": float(np.max(err2)),
        "rel_l2_ydelta": float(np.linalg.norm(err2) / np.linalg.norm(u2_ref)),
        "cpu_time_sec": res.cpu_time_sec,
    }

    # Compare Newton-FD across mesh sizes h
    fd_rows = []
    for n_per in [8, 16, 40]:
        h = 0.4 / n_per
        t_fd, u1_fd, u2_fd, cpu_fd, nfev, ok = solve_bvp_newton_fd(intervals, alpha, beta, n_per_interval=n_per)
        u1_ex = np.interp(t_fd, t_ref, u1_ref_fine)
        e_fd = np.abs(u1_fd - u1_ex)
        fd_rows.append({
            "method": f"Newton-FD (h={h:.3f})",
            "h": h,
            "nfev": nfev,
            "l_inf_y": float(np.max(e_fd)),
            "l2_y": float(np.sqrt(np.mean(e_fd ** 2))),
            "rel_l2_y": float(np.linalg.norm(e_fd) / np.linalg.norm(u1_ex)),
            "cpu_time_sec": cpu_fd,
        })

    out = {
        "grid": grid.summary(),
        "ann": ann_metrics,
        "fd_comparison": fd_rows,
        "t_all": grid.t_all.tolist(),
        "u1_ref": u1_ref.tolist(),
        "u2_ref": u2_ref.tolist(),
        "u1_pred": u_pred[:, 0].tolist(),
        "u2_pred": u_pred[:, 1].tolist(),
        "loss_history": res.loss_history,
    }
    with open(os.path.join(RESULTS_DIR, "exp5_nonlinear_bvp.json"), "w") as f:
        json.dump(out, f, indent=2)

    print("=== EXP 5: 2ND-ORDER NONLINEAR BVP ON HYBRID TIME SCALE ===")
    print(f"{ann_metrics['method']} | Adam={ann_metrics['adam_epochs']} LBFGS={ann_metrics['lbfgs_iters']} | "
          f"Linf(y)={ann_metrics['l_inf_y']:.2e} RelL2(y)={ann_metrics['rel_l2_y']:.2e} RelL2(y^D)={ann_metrics['rel_l2_ydelta']:.2e} | CPU={ann_metrics['cpu_time_sec']:.3f}s")
    for row in fd_rows:
        print(f"{row['method']:20s} | nfev={row['nfev']:3d} | Linf(y)={row['l_inf_y']:.2e} RelL2(y)={row['rel_l2_y']:.2e} | CPU={row['cpu_time_sec']:.5f}s")


if __name__ == "__main__":
    run_exp5()
