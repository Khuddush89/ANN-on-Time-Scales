"""Experiment 3: 2D Coupled Nonlinear Lotka-Volterra System on a Hybrid Seasonal Time Scale."""
import json
import os
import numpy as np
import torch
from scipy.integrate import solve_ivp

from ts_ann.timescales import make_hybrid_grid
from ts_ann.solver import TimeScaleMLP, HybridTrainer, compute_delta_derivative, ts_euler_ivp, ts_rk4_hybrid_ivp

torch.set_default_dtype(torch.float64)
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def lv_rhs_np(t, u, alpha=0.8, beta=0.5, delta=0.3, gamma=0.6):
    x, y = u[0], u[1]
    return np.array([alpha * x - beta * x * y, delta * x * y - gamma * y], dtype=float)


def reference_hybrid_lv(intervals, u0, t_eval_all):
    """High-precision DOP853 on continuous seasons + exact delta-jump across dormant gaps."""
    sols = []
    u_cur = np.array(u0, dtype=float).copy()
    for idx, (a, b) in enumerate(intervals):
        sol = solve_ivp(lv_rhs_np, (a, b), u_cur, method="DOP853", rtol=1e-13, atol=1e-15, dense_output=True)
        sols.append((a, b, sol))
        u_end = sol.y[:, -1]
        if idx + 1 < len(intervals):
            mu = intervals[idx + 1][0] - b
            u_cur = u_end + mu * lv_rhs_np(b, u_end)

    out = np.zeros((len(t_eval_all), 2), dtype=float)
    for i, tv in enumerate(t_eval_all):
        for (a, b, sol) in sols:
            if a - 1e-12 <= tv <= b + 1e-12:
                out[i] = sol.sol(tv)
                break
    return out


def run_exp3():
    intervals = [(0.0, 1.2), (2.0, 3.2), (4.0, 5.2), (6.0, 7.2)]
    u0 = np.array([1.5, 1.0], dtype=float)
    alpha, beta, delta, gamma = 0.8, 0.5, 0.3, 0.6

    grid = make_hybrid_grid(intervals, n_per_interval=40, name="hybrid_lotka_volterra_2d")
    u_ref = reference_hybrid_lv(intervals, u0, grid.t_all)

    t_d, w_d, t_s, sig_s, mu_s, w_s = grid.to_tensors()
    t_eval = torch.tensor(grid.t_all, dtype=torch.float64).reshape(-1, 1)
    u0_t = torch.tensor(u0, dtype=torch.float64).reshape(1, 2)
    total_measure = float(w_d.sum().item() + w_s.sum().item())

    torch.manual_seed(42)
    np.random.seed(42)
    model = TimeScaleMLP(out_dim=2, hidden_dims=(40, 40), t_min=grid.t_min, t_max=grid.t_max, intervals=intervals)

    def trial_fn(t):
        return u0_t + t * model(t)

    def loss_fn():
        dense_pair, scat_triple = compute_delta_derivative(trial_fn, t_d, t_s, sig_s, mu_s)
        ud, ud_del = dense_pair
        xd, yd = ud[:, 0:1], ud[:, 1:2]
        res_d = ud_del - torch.cat([alpha * xd - beta * xd * yd, delta * xd * yd - gamma * yd], dim=1)

        us, _, us_del = scat_triple
        xs, ys = us[:, 0:1], us[:, 1:2]
        res_s = us_del - torch.cat([alpha * xs - beta * xs * ys, delta * xs * ys - gamma * ys], dim=1)

        loss_d = (w_d * res_d.pow(2).sum(dim=1, keepdim=True)).sum()
        loss_s = (w_s * res_s.pow(2).sum(dim=1, keepdim=True)).sum()
        return (loss_d + 10.0 * loss_s) / total_measure

    trainer = HybridTrainer(model, loss_fn, adam_lr=8e-3, lbfgs_max_iter=600)
    res = trainer.train(strategy="adaptive", max_adam_epochs=2500, min_adam_epochs=200, window=100, tau_rel=5e-3, tau_grad=0.05)

    with torch.no_grad():
        u_pred = trial_fn(t_eval).numpy()

    err = np.abs(u_pred - u_ref)
    ann_metrics = {
        "method": "TS-ANN (1-40-40-2, Adaptive)",
        "params": model.num_parameters(),
        "adam_epochs": res.adam_epochs,
        "lbfgs_iters": res.lbfgs_iters,
        "final_loss": res.final_loss,
        "l_inf_x": float(np.max(err[:, 0])),
        "l_inf_y": float(np.max(err[:, 1])),
        "l_inf_all": float(np.max(err)),
        "l2_all": float(np.sqrt(np.mean(err ** 2))),
        "rel_l2_all": float(np.linalg.norm(err) / np.linalg.norm(u_ref)),
        "cpu_time_sec": res.cpu_time_sec,
    }

    baselines = []
    for h in [0.05, 0.02, 0.01]:
        t_eu, u_eu, cpu_eu = ts_euler_ivp(lv_rhs_np, u0, intervals, h)
        u_ref_eu = reference_hybrid_lv(intervals, u0, t_eu)
        e_eu = np.abs(u_eu - u_ref_eu)
        baselines.append({
            "method": f"TS-Euler (h={h})",
            "h": h,
            "l_inf_all": float(np.max(e_eu)),
            "l2_all": float(np.sqrt(np.mean(e_eu ** 2))),
            "rel_l2_all": float(np.linalg.norm(e_eu) / np.linalg.norm(u_ref_eu)),
            "cpu_time_sec": cpu_eu,
        })
    t_rk, u_rk, cpu_rk = ts_rk4_hybrid_ivp(lv_rhs_np, u0, intervals, 0.05)
    u_ref_rk = reference_hybrid_lv(intervals, u0, t_rk)
    e_rk = np.abs(u_rk - u_ref_rk)
    baselines.append({
        "method": "TS-RK4 (h=0.05)",
        "h": 0.05,
        "l_inf_all": float(np.max(e_rk)),
        "l2_all": float(np.sqrt(np.mean(e_rk ** 2))),
        "rel_l2_all": float(np.linalg.norm(e_rk) / np.linalg.norm(u_ref_rk)),
        "cpu_time_sec": cpu_rk,
    })

    out = {
        "grid": grid.summary(),
        "ann": ann_metrics,
        "baselines": baselines,
        "t_all": grid.t_all.tolist(),
        "u_ref": u_ref.tolist(),
        "u_pred": u_pred.tolist(),
        "loss_history": res.loss_history,
    }
    with open(os.path.join(RESULTS_DIR, "exp3_lotka_volterra_2d.json"), "w") as f:
        json.dump(out, f, indent=2)

    print("=== EXP 3: 2D LOTKA-VOLTERRA ON HYBRID TIME SCALE ===")
    print(f"{ann_metrics['method']} | Adam={ann_metrics['adam_epochs']} LBFGS={ann_metrics['lbfgs_iters']} | "
          f"Linf={ann_metrics['l_inf_all']:.2e} RelL2={ann_metrics['rel_l2_all']:.2e} | CPU={ann_metrics['cpu_time_sec']:.3f}s")
    for b in baselines:
        print(f"{b['method']:18s} | Linf={b['l_inf_all']:.2e} RelL2={b['rel_l2_all']:.2e} | CPU={b['cpu_time_sec']:.5f}s")


if __name__ == "__main__":
    run_exp3()
