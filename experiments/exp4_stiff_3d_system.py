"""Experiment 4: 3D Coupled Nonlinear Stiff Reaction System on a Hybrid Time Scale.
Demonstrates multi-dimensional (d=3) coupled nonlinear dynamics and stability
advantage over Explicit Time-Scale Euler at coarse step sizes."""
import json
import os
import numpy as np
import torch
from scipy.integrate import solve_ivp

from ts_ann.timescales import make_hybrid_grid
from ts_ann.solver import TimeScaleMLP, HybridTrainer, compute_delta_derivative, ts_euler_ivp

torch.set_default_dtype(torch.float64)
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def stiff3d_rhs_np(t, u):
    u1, u2, u3 = u[0], u[1], u[2]
    return np.array([
        -12.0 * u1 + 2.0 * u2 * u3 + 1.0,
        12.0 * u1 - 3.0 * u2 - 2.0 * u2 * u3,
        3.0 * u2 - 4.0 * u3,
    ], dtype=float)


def reference_stiff3d(intervals, u0, t_eval_all):
    """High-precision Radau (implicit stiff solver) on continuous segments + exact delta jumps."""
    sols = []
    u_cur = np.array(u0, dtype=float).copy()
    for idx, (a, b) in enumerate(intervals):
        sol = solve_ivp(stiff3d_rhs_np, (a, b), u_cur, method="Radau", rtol=1e-12, atol=1e-14, dense_output=True)
        sols.append((a, b, sol))
        u_end = sol.y[:, -1]
        if idx + 1 < len(intervals):
            mu = intervals[idx + 1][0] - b
            u_cur = u_end + mu * stiff3d_rhs_np(b, u_end)

    out = np.zeros((len(t_eval_all), 3), dtype=float)
    for i, tv in enumerate(t_eval_all):
        for (a, b, sol) in sols:
            if a - 1e-12 <= tv <= b + 1e-12:
                out[i] = sol.sol(tv)
                break
    return out


def run_exp4():
    intervals = [(0.0, 0.4), (0.5, 0.9), (1.0, 1.4)]
    u0 = np.array([1.0, 0.2, 0.1], dtype=float)
    grid = make_hybrid_grid(intervals, n_per_interval=40, name="hybrid_stiff_3d")
    u_ref = reference_stiff3d(intervals, u0, grid.t_all)

    t_d, w_d, t_s, sig_s, mu_s, w_s = grid.to_tensors()
    t_eval = torch.tensor(grid.t_all, dtype=torch.float64).reshape(-1, 1)
    u0_t = torch.tensor(u0, dtype=torch.float64).reshape(1, 3)
    total_measure = float(w_d.sum().item() + w_s.sum().item())

    torch.manual_seed(42)
    np.random.seed(42)
    model = TimeScaleMLP(out_dim=3, hidden_dims=(40, 40), t_min=grid.t_min, t_max=grid.t_max, intervals=intervals)

    def trial_fn(t):
        return u0_t + t * model(t)

    def rhs_torch(u):
        u1, u2, u3 = u[:, 0:1], u[:, 1:2], u[:, 2:3]
        f1 = -12.0 * u1 + 2.0 * u2 * u3 + 1.0
        f2 = 12.0 * u1 - 3.0 * u2 - 2.0 * u2 * u3
        f3 = 3.0 * u2 - 4.0 * u3
        return torch.cat([f1, f2, f3], dim=1)

    def loss_fn():
        dense_pair, scat_triple = compute_delta_derivative(trial_fn, t_d, t_s, sig_s, mu_s)
        ud, ud_del = dense_pair
        res_d = ud_del - rhs_torch(ud)
        us, _, us_del = scat_triple
        res_s = us_del - rhs_torch(us)
        loss_d = (w_d * res_d.pow(2).sum(dim=1, keepdim=True)).sum()
        loss_s = (w_s * res_s.pow(2).sum(dim=1, keepdim=True)).sum()
        return (loss_d + 10.0 * loss_s) / total_measure

    trainer = HybridTrainer(model, loss_fn, adam_lr=8e-3, lbfgs_max_iter=600)
    res = trainer.train(strategy="adaptive", max_adam_epochs=2000, min_adam_epochs=200, window=100, tau_rel=5e-3, tau_grad=0.05)

    with torch.no_grad():
        u_pred = trial_fn(t_eval).numpy()
    err = np.abs(u_pred - u_ref)

    ann_metrics = {
        "method": "TS-ANN (2-40-40-3, Adaptive)",
        "params": model.num_parameters(),
        "adam_epochs": res.adam_epochs,
        "lbfgs_iters": res.lbfgs_iters,
        "final_loss": res.final_loss,
        "l_inf_components": [float(np.max(err[:, j])) for j in range(3)],
        "l_inf_all": float(np.max(err)),
        "l2_all": float(np.sqrt(np.mean(err ** 2))),
        "rel_l2_all": float(np.linalg.norm(err) / np.linalg.norm(u_ref)),
        "cpu_time_sec": res.cpu_time_sec,
    }

    # Compare against Explicit Time-Scale Euler across step sizes including unstable regime h=0.2 (> 2/12 = 0.167)
    euler_rows = []
    for h in [0.20, 0.10, 0.05, 0.01]:
        t_eu, u_eu, cpu_eu = ts_euler_ivp(stiff3d_rhs_np, u0, intervals, h)
        u_ref_eu = reference_stiff3d(intervals, u0, t_eu)
        e_eu = np.abs(u_eu - u_ref_eu)
        euler_rows.append({
            "method": f"TS-Euler (h={h:.2f})",
            "h": h,
            "stable": bool(h < 2.0 / 12.0),
            "l_inf_all": float(np.max(e_eu)),
            "l2_all": float(np.sqrt(np.mean(e_eu ** 2))),
            "rel_l2_all": float(np.linalg.norm(e_eu) / np.linalg.norm(u_ref_eu)),
            "cpu_time_sec": cpu_eu,
        })

    out = {
        "grid": grid.summary(),
        "ann": ann_metrics,
        "euler_comparison": euler_rows,
        "t_all": grid.t_all.tolist(),
        "u_ref": u_ref.tolist(),
        "u_pred": u_pred.tolist(),
        "loss_history": res.loss_history,
    }
    with open(os.path.join(RESULTS_DIR, "exp4_stiff_3d.json"), "w") as f:
        json.dump(out, f, indent=2)

    print("=== EXP 4: 3D STIFF COUPLED NONLINEAR SYSTEM ===")
    print(f"{ann_metrics['method']} | Adam={ann_metrics['adam_epochs']} LBFGS={ann_metrics['lbfgs_iters']} | "
          f"Linf={ann_metrics['l_inf_all']:.2e} RelL2={ann_metrics['rel_l2_all']:.2e} | CPU={ann_metrics['cpu_time_sec']:.3f}s")
    for row in euler_rows:
        print(f"{row['method']:18s} | stable={str(row['stable']):5s} | Linf={row['l_inf_all']:.2e} RelL2={row['rel_l2_all']:.2e} | CPU={row['cpu_time_sec']:.5f}s")


if __name__ == "__main__":
    run_exp4()
