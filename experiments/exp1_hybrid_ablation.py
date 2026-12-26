"""Experiment 1: Nonlinear Logistic Dynamic Equation on a Non-Uniform Hybrid Time Scale
and Optimizer-Switching Ablation Study."""
import json
import os
import numpy as np
import torch

from ts_ann.timescales import make_hybrid_grid
from ts_ann.solver import TimeScaleMLP, HybridTrainer, compute_delta_derivative, ts_euler_ivp

torch.set_default_dtype(torch.float64)
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def exact_hybrid_logistic(intervals, r=1.2, K=1.0, y0=0.15):
    """Exact closed-form solution on each continuous subinterval + exact delta jumps."""
    seg_inits = []
    y_cur = y0
    for idx, (a, b) in enumerate(intervals):
        seg_inits.append((a, b, y_cur))
        y_end = (K * y_cur) / (y_cur + (K - y_cur) * np.exp(-r * (b - a)))
        if idx + 1 < len(intervals):
            mu = intervals[idx + 1][0] - b
            y_cur = y_end + mu * r * y_end * (1.0 - y_end / K)

    def eval_fn(t_arr):
        t_arr = np.asarray(t_arr, dtype=float)
        out = np.empty_like(t_arr)
        for i, tv in enumerate(t_arr):
            for (a, b, ya) in seg_inits:
                if a - 1e-12 <= tv <= b + 1e-12:
                    out[i] = (K * ya) / (ya + (K - ya) * np.exp(-r * (tv - a)))
                    break
        return out

    return eval_fn


def run_exp1():
    intervals = [(0.0, 1.0), (1.2, 2.0), (2.5, 3.5), (4.3, 5.0)]
    r, K, y0 = 1.2, 1.0, 0.15
    grid = make_hybrid_grid(intervals, n_per_interval=40, name="hybrid_nonuniform")
    exact_fn = exact_hybrid_logistic(intervals, r=r, K=K, y0=y0)
    y_exact = exact_fn(grid.t_all)

    t_d, w_d, t_s, sig_s, mu_s, w_s = grid.to_tensors()
    t_eval = torch.tensor(grid.t_all, dtype=torch.float64).reshape(-1, 1)
    total_measure = float(w_d.sum().item() + w_s.sum().item())

    strategies = [
        ("adam_only", dict(strategy="adam", max_adam_epochs=3000)),
        ("lbfgs_only", dict(strategy="lbfgs")),
        ("fixed_200", dict(strategy="fixed", fixed_switch_epoch=200)),
        ("fixed_1000", dict(strategy="fixed", fixed_switch_epoch=1000)),
        ("adaptive", dict(strategy="adaptive", max_adam_epochs=2000, min_adam_epochs=150, window=100, tau_rel=5e-3, tau_grad=0.05)),
        ("plain_mlp_adaptive", dict(strategy="adaptive", max_adam_epochs=2000, min_adam_epochs=150, window=100, tau_rel=5e-3, tau_grad=0.05)),
    ]

    ablation_rows = []
    histories = {}
    best_pred = None

    for name, kwargs in strategies:
        torch.manual_seed(42)
        np.random.seed(42)
        use_intervals = None if name == "plain_mlp_adaptive" else intervals
        model = TimeScaleMLP(out_dim=1, hidden_dims=(32, 32), t_min=grid.t_min, t_max=grid.t_max, intervals=use_intervals)

        def trial_fn(t):
            return y0 + t * model(t)

        def loss_fn():
            dense_pair, scat_triple = compute_delta_derivative(trial_fn, t_d, t_s, sig_s, mu_s)
            yd, yd_del = dense_pair
            res_d = yd_del - r * yd * (1.0 - yd / K)
            ys, _, ys_del = scat_triple
            res_s = ys_del - r * ys * (1.0 - ys / K)
            # Delta-integral weighted MSE + extra weight on scattered jump nodes
            loss_d = (w_d * res_d.pow(2)).sum()
            loss_s = (w_s * res_s.pow(2)).sum()
            return (loss_d + 5.0 * loss_s) / total_measure

        trainer = HybridTrainer(model, loss_fn, adam_lr=1e-2, lbfgs_max_iter=400)
        res = trainer.train(**kwargs)

        with torch.no_grad():
            y_pred = trial_fn(t_eval).numpy().ravel()
        err = np.abs(y_pred - y_exact)
        l_inf = float(np.max(err))
        l2 = float(np.sqrt(np.mean(err ** 2)))
        rel_l2 = float(np.linalg.norm(err) / np.linalg.norm(y_exact))

        row = {
            "strategy": name,
            "params": model.num_parameters(),
            "adam_epochs": res.adam_epochs,
            "switch_epoch": res.switch_epoch,
            "lbfgs_iters": res.lbfgs_iters,
            "lbfgs_evals": res.lbfgs_evals,
            "final_loss": res.final_loss,
            "l_inf_error": l_inf,
            "l2_error": l2,
            "rel_l2_error": rel_l2,
            "cpu_time_sec": res.cpu_time_sec,
        }
        ablation_rows.append(row)
        histories[name] = res.loss_history
        if name == "adaptive":
            best_pred = y_pred

    # Classical Time-Scale Euler comparison across step sizes h
    euler_rows = []
    f_rhs = lambda t, y: np.array([r * y[0] * (1.0 - y[0] / K)])
    for h in [0.1, 0.05, 0.025, 0.01]:
        t_eu, y_eu, cpu_eu = ts_euler_ivp(f_rhs, np.array([y0]), intervals, h)
        y_ex_eu = exact_fn(t_eu)
        err_eu = np.abs(y_eu[:, 0] - y_ex_eu)
        euler_rows.append({
            "method": f"TS-Euler (h={h})",
            "h": h,
            "n_steps": len(t_eu) - 1,
            "l_inf_error": float(np.max(err_eu)),
            "l2_error": float(np.sqrt(np.mean(err_eu ** 2))),
            "rel_l2_error": float(np.linalg.norm(err_eu) / np.linalg.norm(y_ex_eu)),
            "cpu_time_sec": cpu_eu,
        })

    out = {
        "grid": grid.summary(),
        "ablation": ablation_rows,
        "euler_comparison": euler_rows,
        "t_all": grid.t_all.tolist(),
        "y_exact": y_exact.tolist(),
        "y_pred_adaptive": best_pred.tolist(),
        "histories": {k: v for k, v in histories.items()},
    }
    with open(os.path.join(RESULTS_DIR, "exp1_hybrid_ablation.json"), "w") as f:
        json.dump(out, f, indent=2)

    print("=== EXP 1: HYBRID LOGISTIC ABLATION ===")
    for row in ablation_rows:
        print(f"{row['strategy']:12s} | Adam={row['adam_epochs']:4d} | LBFGS={row['lbfgs_iters']:3d} | "
              f"Loss={row['final_loss']:.2e} | Linf={row['l_inf_error']:.2e} | RelL2={row['rel_l2_error']:.2e} | CPU={row['cpu_time_sec']:.3f}s")
    print("--- TS-Euler ---")
    for row in euler_rows:
        print(f"{row['method']:18s} | Linf={row['l_inf_error']:.2e} | RelL2={row['rel_l2_error']:.2e} | CPU={row['cpu_time_sec']:.5f}s")


if __name__ == "__main__":
    run_exp1()
