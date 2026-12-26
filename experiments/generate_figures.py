"""Generate publication-quality PDF figures (300 DPI) from saved experiment JSONs."""
import json
import os
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

BASE = os.path.join(os.path.dirname(__file__), "..")
RES = os.path.join(BASE, "results")
FIGS = os.path.join(BASE, "figures")
os.makedirs(FIGS, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 10.5,
    "axes.titlesize": 11,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    "lines.linewidth": 1.8,
    "savefig.bbox": "tight",
    "savefig.dpi": 300,
})


def load_json(name):
    with open(os.path.join(RES, name), "r") as f:
        return json.load(f)


def make_fig1_schematic():
    fig, ax = plt.subplots(figsize=(9.5, 4.1))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.4)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#eef4fb", ec="#1f4e79", lw=1.4, fontsize=9):
        p = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.12",
                                   facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, color="#111111")

    def arrow(x1, y1, x2, y2, color="#333333", style="-|>", rad=0.0):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle=style, color=color, lw=1.3,
                                    connectionstyle=f"arc3,rad={rad}"))

    box(0.2, 1.75, 1.8, 0.95, "Time-Scale Node\n" + r"$t \in \mathbb{T}^\kappa$" + "\n" + r"($\mu(t) = \sigma(t) - t$)", fc="#f5f5f5", ec="#444444")
    box(2.4, 1.75, 2.0, 0.95, "Topology-Aware\nEmbedding\n" + r"$\Phi_{\mathbb{T}}(t) = (\tilde{t}, \tilde{k}(t))$", fc="#e8f3e8", ec="#2e6b3e")
    arrow(2.08, 2.22, 2.34, 2.22)

    box(4.9, 2.95, 2.3, 1.05, "Right-Dense (" + r"$\mu(t)=0$" + ")\nReverse-Mode AD:\n" + r"$\hat{y}^\Delta(t;\theta) = \partial_t \hat{y}(t;\theta)$", fc="#e7f0fa", ec="#1b4f72")
    arrow(4.48, 2.48, 4.84, 3.38, color="#1b4f72")

    box(4.9, 0.45, 2.3, 1.25, "Right-Scattered (" + r"$\mu(t)>0$" + ")\nTwo-Point Graph Coupling:\n" + r"$\hat{y}^\Delta(t;\theta) = \frac{\hat{y}(\sigma(t);\theta) - \hat{y}(t;\theta)}{\mu(t)}$", fc="#fdf2e9", ec="#a04000")
    arrow(4.48, 1.98, 4.84, 1.15, color="#a04000")

    box(7.65, 2.35, 2.15, 1.15, r"$\Delta$-Integral Residual Loss" + "\n" + r"$\mathcal{L}(\theta) = \sum \omega_i \|\mathcal{R}_i\|^2$" + "\n(Hard/Soft IC & BC)", fc="#f4ecf7", ec="#5b2c6f")
    arrow(7.28, 3.45, 7.60, 3.05, color="#1b4f72")
    arrow(7.28, 1.15, 7.60, 2.65, color="#a04000")

    box(7.65, 0.55, 2.15, 1.15, "Hybrid Two-Stage Opt.\nAdam " + r"$\to$" + " Adaptive Switch\n" + r"$\to$" + " L-BFGS (Wolfe)", fc="#fdebd0", ec="#935116")
    arrow(8.72, 2.27, 8.72, 1.78, color="#5b2c6f")

    ax.annotate("", xy=(3.4, 1.65), xytext=(7.60, 0.90),
                arrowprops=dict(arrowstyle="-|>", color="#b03a2e", lw=1.4, linestyle="--",
                                connectionstyle="arc3,rad=-0.18"))
    ax.text(5.45, 0.08, r"Backpropagation $\nabla_\theta \mathcal{L}$ (local AD + two-point $\mu^{-1}$ adjoint)",
            ha="center", va="center", fontsize=8.8, color="#b03a2e", style="italic")

    ax.set_title(r"Hybrid $\Delta$-Derivative Backpropagation Architecture on Arbitrary Time Scales", fontsize=11.5, fontweight="bold", pad=6)
    fig.savefig(os.path.join(FIGS, "fig1_delta_backprop_schematic.pdf"))
    plt.close(fig)


def make_fig2_exp1():
    d = load_json("exp1_hybrid_ablation.json")
    t = np.array(d["t_all"])
    y_ex = np.array(d["y_exact"])
    y_pr = np.array(d["y_pred_adaptive"])
    intervals = [(0.0, 1.0), (1.2, 2.0), (2.5, 3.5), (4.3, 5.0)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.9))

    for idx, (a, b) in enumerate(intervals):
        mask = (t >= a - 1e-9) & (t <= b + 1e-9)
        ax1.plot(t[mask], y_ex[mask], "k-", lw=2.2, label="Exact Solution" if idx == 0 else None)
        ax1.plot(t[mask], y_pr[mask], "--", color="#d62728", lw=1.7, label="TS-ANN (Adaptive)" if idx == 0 else None)
        if idx + 1 < len(intervals):
            next_a = intervals[idx + 1][0]
            ax1.axvspan(b, next_a, color="#f0f0f0", alpha=0.85, zorder=0)
            y_b = y_ex[mask][-1]
            mask_n = (t >= next_a - 1e-9) & (t <= intervals[idx + 1][1] + 1e-9)
            y_na = y_ex[mask_n][0]
            ax1.plot([b, next_a], [y_b, y_na], ":", color="#1f77b4", lw=1.4,
                     label=r"Discrete $\Delta$-Jump" if idx == 0 else None)
            ax1.scatter([b, next_a], [y_b, y_na], s=22, color="#1f77b4", zorder=5)

    ax1.set_xlabel(r"Time $t \in \mathbb{T}_1$")
    ax1.set_ylabel(r"$y(t)$")
    ax1.set_title(r"(a) Nonlinear Logistic Dynamics on Hybrid $\mathbb{T}_1$")
    ax1.legend(loc="lower right", frameon=True)

    styles = {
        "adam_only": ("#7f7f7f", "-", "Adam only (3000 ep)"),
        "lbfgs_only": ("#2ca02c", "-.", "L-BFGS only"),
        "fixed_200": ("#1f77b4", "--", "Fixed switch (ep 200)"),
        "adaptive": ("#d62728", "-", "Adaptive switch (ep 930)"),
        "plain_mlp_adaptive": ("#9467bd", ":", "Plain MLP (no embedding)"),
    }
    for key, (col, ls, lbl) in styles.items():
        hist = np.array(d["histories"][key])
        ax2.semilogy(np.arange(1, len(hist) + 1), np.maximum(hist, 1e-16), color=col, linestyle=ls, label=lbl)

    sw = [r["switch_epoch"] for r in d["ablation"] if r["strategy"] == "adaptive"][0]
    ax2.axvline(sw, color="#d62728", linestyle=":", lw=1.2, alpha=0.8)
    ax2.text(sw + 40, 2e-2, f"Switch $k^*={sw}$", color="#d62728", fontsize=8.5)
    ax2.set_xlabel("Optimization Step (Adam Epochs + L-BFGS Evals)")
    ax2.set_ylabel(r"Residual Loss $\mathcal{L}(\theta)$")
    ax2.set_title("(b) Optimizer-Switching & Embedding Ablation")
    ax2.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig2_exp1_hybrid_ablation.pdf"))
    plt.close(fig)


def make_fig3_exp2():
    d = load_json("exp2_quantum_scale.json")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.9))

    colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]
    markers = ["o", "s", "^", "D"]
    for idx, (label, traj) in enumerate(d["trajectories"].items()):
        t = np.array(traj["t"])
        ye = np.array(traj["y_exact"])
        yp = np.array(traj["y_pred"])
        ax1.plot(t, ye, "-", color=colors[idx], alpha=0.5, lw=1.4)
        ax1.scatter(t, ye, facecolors="none", edgecolors=colors[idx], marker=markers[idx], s=36, label=f"{label} (Exact)")
        ax1.scatter(t, yp, color=colors[idx], marker="x", s=24, label="TS-ANN" if idx == 0 else None)

    ax1.set_xlabel(r"Time $t \in q^{\mathbb{N}_0}$")
    ax1.set_ylabel(r"$y(t)$")
    ax1.set_title(r"(a) $q$-Riccati Solutions on Quantum Scales $q^{\mathbb{N}_0}$")
    ax1.legend(loc="upper right", ncol=2, fontsize=7.8, frameon=True)

    qs = sorted(list(set(r["q"] for r in d["rows"])))
    mu_w = [next(r["rel_l2_error"] for r in d["rows"] if r["q"] == q and r["weighting"] == "mu_weighted") for q in qs]
    unw = [next(r["rel_l2_error"] for r in d["rows"] if r["q"] == q and r["weighting"] == "unweighted") for q in qs]
    x = np.arange(len(qs))
    w = 0.34
    ax2.bar(x - w / 2, mu_w, width=w, color="#1f77b4", label=r"$\mu$-Weighted ($\Delta$-Integral)")
    ax2.bar(x + w / 2, unw, width=w, color="#ff7f0e", label="Unweighted Collocation")
    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"$q={q:.2f}$" for q in qs])
    ax2.set_ylabel(r"Relative $L^2$ Error")
    ax2.set_title(r"(b) Graininess Weighting Comparison on $q^{\mathbb{N}_0}$")
    ax2.legend(loc="lower left", frameon=True)

    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig3_exp2_quantum_scale.pdf"))
    plt.close(fig)


def make_fig4_exp3():
    d = load_json("exp3_lotka_volterra_2d.json")
    t = np.array(d["t_all"])
    u_ref = np.array(d["u_ref"])
    u_pr = np.array(d["u_pred"])
    intervals = [(0.0, 1.2), (2.0, 3.2), (4.0, 5.2), (6.0, 7.2)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.9))

    for idx, (a, b) in enumerate(intervals):
        m = (t >= a - 1e-9) & (t <= b + 1e-9)
        ax1.plot(t[m], u_ref[m, 0], "k-", lw=2.0, label="Prey $x$ (Ref)" if idx == 0 else None)
        ax1.plot(t[m], u_pr[m, 0], "--", color="#1f77b4", lw=1.7, label="Prey $x$ (TS-ANN)" if idx == 0 else None)
        ax1.plot(t[m], u_ref[m, 1], "-", color="#555555", lw=2.0, label="Predator $y$ (Ref)" if idx == 0 else None)
        ax1.plot(t[m], u_pr[m, 1], "--", color="#d62728", lw=1.7, label="Predator $y$ (TS-ANN)" if idx == 0 else None)
        if idx + 1 < len(intervals):
            ax1.axvspan(b, intervals[idx + 1][0], color="#f0f0f0", alpha=0.85, zorder=0)

        ax2.plot(u_ref[m, 0], u_ref[m, 1], "k-", lw=2.0, label="Continuous Orbit (Ref)" if idx == 0 else None)
        ax2.plot(u_pr[m, 0], u_pr[m, 1], "--", color="#d62728", lw=1.6, label="TS-ANN Orbit" if idx == 0 else None)
        if idx + 1 < len(intervals):
            mn = (t >= intervals[idx + 1][0] - 1e-9) & (t <= intervals[idx + 1][1] + 1e-9)
            ax2.annotate("", xy=(u_ref[mn, 0][0], u_ref[mn, 1][0]), xytext=(u_ref[m, 0][-1], u_ref[m, 1][-1]),
                         arrowprops=dict(arrowstyle="-|>", color="#1f77b4", lw=1.4, ls=":"))

    ax2.plot([], [], ":", color="#1f77b4", lw=1.5, label=r"Discrete $\Delta$-Jump ($\mu=0.8$)")
    ax1.set_xlabel(r"Time $t \in \mathbb{T}_{\mathrm{LV}}$")
    ax1.set_ylabel("Population Density")
    ax1.set_title(r"(a) 2D Lotka--Volterra Trajectories on Hybrid $\mathbb{T}_{\mathrm{LV}}$")
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True)

    ax2.set_xlabel(r"Prey $x(t)$")
    ax2.set_ylabel(r"Predator $y(t)$")
    ax2.set_title(r"(b) Hybrid Phase Portrait with $\Delta$-Jumps")
    ax2.legend(loc="best", fontsize=8.0, frameon=True)

    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig4_exp3_lotka_volterra.pdf"))
    plt.close(fig)


def make_fig5_exp4():
    d = load_json("exp4_stiff_3d.json")
    t = np.array(d["t_all"])
    u_ref = np.array(d["u_ref"])
    u_pr = np.array(d["u_pred"])
    intervals = [(0.0, 0.4), (0.5, 0.9), (1.0, 1.4)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.9))
    cols = ["#1f77b4", "#2ca02c", "#d62728"]
    for idx, (a, b) in enumerate(intervals):
        m = (t >= a - 1e-9) & (t <= b + 1e-9)
        for j in range(3):
            ax1.plot(t[m], u_ref[m, j], "-", color=cols[j], lw=2.2, alpha=0.5, label=f"$u_{j+1}$ (Radau Ref)" if idx == 0 else None)
            ax1.plot(t[m], u_pr[m, j], "--", color=cols[j], lw=1.6, label=f"$u_{j+1}$ (TS-ANN)" if idx == 0 else None)
        if idx + 1 < len(intervals):
            ax1.axvspan(b, intervals[idx + 1][0], color="#f0f0f0", alpha=0.85, zorder=0)

    ax1.set_xlabel(r"Time $t \in \mathbb{T}_{\mathrm{stiff}}$")
    ax1.set_ylabel(r"State Components $u_1, u_2, u_3$")
    ax1.set_title(r"(a) 3D Stiff Coupled Reaction System on $\mathbb{T}_{\mathrm{stiff}}$")
    ax1.legend(loc="upper right", ncol=2, fontsize=7.6, frameon=True)

    labels = [r["method"] for r in d["euler_comparison"]] + ["TS-ANN\n(Adaptive)"]
    vals = [r["rel_l2_all"] for r in d["euler_comparison"]] + [d["ann"]["rel_l2_all"]]
    bar_colors = ["#c0392b" if not r["stable"] else "#7f8c8d" for r in d["euler_comparison"]] + ["#1f77b4"]
    x = np.arange(len(labels))
    ax2.bar(x, vals, color=bar_colors, width=0.55)
    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels([l.replace(" ", "\n") for l in labels], fontsize=8.2)
    ax2.set_ylabel(r"Relative $L^2$ Error (log scale)")
    ax2.set_title("(b) Stiffness Stability: TS-Euler vs. TS-ANN")
    ax2.annotate("Unstable\n" + r"($h > 2/|\lambda_1|$)", xy=(0, vals[0]), xytext=(0.45, vals[0] * 0.35),
                 arrowprops=dict(arrowstyle="->", color="#c0392b"), fontsize=8.2, color="#c0392b", fontweight="bold")

    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig5_exp4_stiff_3d.pdf"))
    plt.close(fig)


def make_fig6_exp5():
    d = load_json("exp5_nonlinear_bvp.json")
    t = np.array(d["t_all"])
    u1_ref = np.array(d["u1_ref"])
    u1_pr = np.array(d["u1_pred"])
    u2_ref = np.array(d["u2_ref"])
    u2_pr = np.array(d["u2_pred"])
    intervals = [(0.0, 0.4), (0.6, 1.0)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.9))

    for idx, (a, b) in enumerate(intervals):
        m = (t >= a - 1e-9) & (t <= b + 1e-9)
        ax1.plot(t[m], u1_ref[m], "k-", lw=2.2, label=r"$y(t)$ (Newton-FD Ref)" if idx == 0 else None)
        ax1.plot(t[m], u1_pr[m], "--", color="#1f77b4", lw=1.8, label=r"$y(t)$ (TS-ANN)" if idx == 0 else None)
        ax1.plot(t[m], u2_ref[m], "-", color="#555555", lw=2.0, label=r"$y^\Delta(t)$ (Ref)" if idx == 0 else None)
        ax1.plot(t[m], u2_pr[m], "--", color="#d62728", lw=1.7, label=r"$y^\Delta(t)$ (TS-ANN)" if idx == 0 else None)
        if idx == 0:
            ax1.axvspan(0.4, 0.6, color="#f0f0f0", alpha=0.85, zorder=0)

    ax1.scatter([0.0, 1.0], [1.0, 0.5], color="#1f77b4", s=45, zorder=6, label="Hard Dirichlet BCs")
    ax1.set_xlabel(r"Time $t \in \mathbb{T}_{\mathrm{BVP}}$")
    ax1.set_ylabel(r"State $y(t)$ and Slope $y^\Delta(t)$")
    ax1.set_title(r"(a) 2nd-Order Nonlinear BVP on Hybrid $\mathbb{T}_{\mathrm{BVP}}$")
    ax1.legend(loc="best", fontsize=8.0, frameon=True)

    err1 = np.abs(u1_pr - u1_ref)
    for idx, (a, b) in enumerate(intervals):
        m = (t >= a - 1e-9) & (t <= b + 1e-9)
        ax2.semilogy(t[m], np.maximum(err1[m], 1e-12), "-", color="#1f77b4", lw=1.8,
                     label=r"$|y_{\mathrm{ANN}} - y_{\mathrm{ref}}|$" if idx == 0 else None)
    ax2.axvspan(0.4, 0.6, color="#f0f0f0", alpha=0.85, zorder=0)
    for row, col, ls in zip(d["fd_comparison"], ["#e67e22", "#8e44ad", "#27ae60"], ["--", "-.", ":"]):
        ax2.axhline(row["l_inf_y"], color=col, linestyle=ls, lw=1.4, label=f"{row['method']} " + r"$L^\infty$")
    ax2.set_xlabel(r"Time $t \in \mathbb{T}_{\mathrm{BVP}}$")
    ax2.set_ylabel("Absolute Error (log scale)")
    ax2.set_title(r"(b) Pointwise Error vs. Newton--FD $L^\infty$ Benchmarks")
    ax2.legend(loc="lower right", fontsize=8.0, frameon=True)

    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig6_exp5_nonlinear_bvp.pdf"))
    plt.close(fig)


def export_summary_csv():
    e1 = load_json("exp1_hybrid_ablation.json")
    e2 = load_json("exp2_quantum_scale.json")
    e3 = load_json("exp3_lotka_volterra_2d.json")
    e4 = load_json("exp4_stiff_3d.json")
    e5 = load_json("exp5_nonlinear_bvp.json")

    rows = [
        ["Benchmark", "Dimension", "TimeScale", "Params", "AdamEpochs", "LBFGSIters", "LinfError", "RelL2Error", "CPUTimeSec"],
        ["Exp1_HybridLogistic_Adaptive", 1, "Hybrid_nonuniform", e1["ablation"][4]["params"], e1["ablation"][4]["adam_epochs"], e1["ablation"][4]["lbfgs_iters"], f"{e1['ablation'][4]['l_inf_error']:.3e}", f"{e1['ablation'][4]['rel_l2_error']:.3e}", f"{e1['ablation'][4]['cpu_time_sec']:.3f}"],
        ["Exp2_Quantum_q1.10_muW", 1, "Quantum_q1.10", e2["rows"][2]["params"], e2["rows"][2]["adam_epochs"], e2["rows"][2]["lbfgs_iters"], f"{e2['rows'][2]['l_inf_error']:.3e}", f"{e2['rows'][2]['rel_l2_error']:.3e}", f"{e2['rows'][2]['cpu_time_sec']:.3f}"],
        ["Exp3_LotkaVolterra_2D", 2, "Hybrid_seasonal", e3["ann"]["params"], e3["ann"]["adam_epochs"], e3["ann"]["lbfgs_iters"], f"{e3['ann']['l_inf_all']:.3e}", f"{e3['ann']['rel_l2_all']:.3e}", f"{e3['ann']['cpu_time_sec']:.3f}"],
        ["Exp4_StiffReaction_3D", 3, "Hybrid_stiff", e4["ann"]["params"], e4["ann"]["adam_epochs"], e4["ann"]["lbfgs_iters"], f"{e4['ann']['l_inf_all']:.3e}", f"{e4['ann']['rel_l2_all']:.3e}", f"{e4['ann']['cpu_time_sec']:.3f}"],
        ["Exp5_NonlinearBVP_2ndOrder", 2, "Hybrid_BVP", e5["ann"]["params"], e5["ann"]["adam_epochs"], e5["ann"]["lbfgs_iters"], f"{e5['ann']['l_inf_y']:.3e}", f"{e5['ann']['rel_l2_y']:.3e}", f"{e5['ann']['cpu_time_sec']:.3f}"],
    ]
    with open(os.path.join(RES, "summary_all_benchmarks.csv"), "w", newline="") as f:
        csv.writer(f).writerows(rows)


if __name__ == "__main__":
    make_fig1_schematic()
    make_fig2_exp1()
    make_fig3_exp2()
    make_fig4_exp3()
    make_fig5_exp4()
    make_fig6_exp5()
    export_summary_csv()
    print("Generated all 6 publication PDF figures and summary_all_benchmarks.csv")
