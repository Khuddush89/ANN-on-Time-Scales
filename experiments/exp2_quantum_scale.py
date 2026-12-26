"""Experiment 2: Nonlinear q-Riccati Dynamic Equation on Quantum Time Scales T_q = q^{N_0}."""
import json
import os
import numpy as np
import torch

from ts_ann.timescales import make_quantum_grid
from ts_ann.solver import TimeScaleMLP, HybridTrainer, compute_delta_derivative

torch.set_default_dtype(torch.float64)
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def exact_quantum_riccati(nodes, y0=0.5):
    """Exact solution of y^Delta(t) = -y(t)^2 + 1/(1+t) on purely scattered T_q."""
    y = np.zeros(len(nodes), dtype=float)
    y[0] = y0
    for k in range(len(nodes) - 1):
        t = nodes[k]
        mu = nodes[k + 1] - t
        y[k + 1] = y[k] + mu * (-y[k] ** 2 + 1.0 / (1.0 + t))
    return y


def run_exp2():
    q_values = [1.05, 1.10, 1.20, 1.40]
    y0 = 0.5
    rows = []
    trajectories = {}

    for q in q_values:
        n_steps = int(np.floor(np.log(5.0) / np.log(q)))
        grid = make_quantum_grid(q=q, n_steps=n_steps, t0=1.0)
        y_exact = exact_quantum_riccati(grid.t_all, y0=y0)
        _, _, t_s, sig_s, mu_s, w_s = grid.to_tensors()
        t_eval = torch.tensor(grid.t_all, dtype=torch.float64).reshape(-1, 1)

        for weighting in ["mu_weighted", "unweighted"]:
            torch.manual_seed(42)
            np.random.seed(42)
            model = TimeScaleMLP(out_dim=1, hidden_dims=(24, 24), t_min=grid.t_min, t_max=grid.t_max)

            def trial_fn(t):
                return y0 + (t - grid.t_min) * model(t)

            w_use = w_s / w_s.sum() if weighting == "mu_weighted" else torch.ones_like(w_s) / len(w_s)

            def loss_fn():
                _, scat_triple = compute_delta_derivative(trial_fn, torch.empty((0, 1)), t_s, sig_s, mu_s)
                ys, _, ys_del = scat_triple
                res = ys_del - (-ys.pow(2) + 1.0 / (1.0 + t_s))
                return (w_use * res.pow(2)).sum()

            trainer = HybridTrainer(model, loss_fn, adam_lr=1e-2, lbfgs_max_iter=300)
            res = trainer.train(strategy="adaptive", max_adam_epochs=1500, min_adam_epochs=150, window=100, tau_rel=5e-3, tau_grad=0.05)

            with torch.no_grad():
                y_pred = trial_fn(t_eval).numpy().ravel()
            err = np.abs(y_pred - y_exact)
            l_inf = float(np.max(err))
            l2 = float(np.sqrt(np.mean(err ** 2)))
            rel_l2 = float(np.linalg.norm(err) / np.linalg.norm(y_exact))

            rows.append({
                "q": q,
                "n_nodes": len(grid.t_all),
                "weighting": weighting,
                "mu_min": float(grid.mu_scat.min()),
                "mu_max": float(grid.mu_scat.max()),
                "mu_ratio": float(grid.mu_scat.max() / grid.mu_scat.min()),
                "params": model.num_parameters(),
                "adam_epochs": res.adam_epochs,
                "lbfgs_iters": res.lbfgs_iters,
                "final_loss": res.final_loss,
                "l_inf_error": l_inf,
                "l2_error": l2,
                "rel_l2_error": rel_l2,
                "cpu_time_sec": res.cpu_time_sec,
            })
            if weighting == "mu_weighted":
                trajectories[f"q={q:.2f}"] = {
                    "t": grid.t_all.tolist(),
                    "y_exact": y_exact.tolist(),
                    "y_pred": y_pred.tolist(),
                }

    out = {"rows": rows, "trajectories": trajectories}
    with open(os.path.join(RESULTS_DIR, "exp2_quantum_scale.json"), "w") as f:
        json.dump(out, f, indent=2)

    print("=== EXP 2: QUANTUM TIME SCALE q^{N_0} ===")
    for row in rows:
        print(f"q={row['q']:.2f} ({row['weighting']:11s}) | N={row['n_nodes']:2d} | mu=[{row['mu_min']:.3f},{row['mu_max']:.3f}] | "
              f"Adam={row['adam_epochs']:4d} LBFGS={row['lbfgs_iters']:3d} | Linf={row['l_inf_error']:.2e} RelL2={row['rel_l2_error']:.2e} | CPU={row['cpu_time_sec']:.3f}s")


if __name__ == "__main__":
    run_exp2()
