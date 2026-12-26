# ANN-on-Time-Scales

Reproducible Python/PyTorch implementation accompanying the manuscript:

> **Artificial Neural Network Methods for Dynamic Equations on Time Scales: Delta-Derivative Backpropagation, Error Analysis, and Multi-Dimensional Benchmarks**  
> Mahammad Khuddush, Svetlin G. Georgiev, Praveen Agarwal

## Overview

This repository provides a unified, double-precision (`float64`) neural solver for linear and nonlinear dynamic equations, coupled multi-dimensional systems, and two-point boundary value problems on arbitrary time scales $\mathbb{T}$ (continuous, discrete, quantum $q^{\mathbb{N}_0}$, and non-uniform hybrid continuous--discrete domains).

### Key Components
- `ts_ann/timescales.py`: Collocation grid builders for hybrid, quantum ($q^{\mathbb{N}_0}$), and harmonic time scales, separating right-dense ($\mu=0$) and right-scattered ($\mu>0$) nodes.
- `ts_ann/solver.py`:
  - `TimeScaleMLP`: Multi-output neural network with topology-aware time-scale embedding $\Phi_{\mathbb{T}}(t) = (\tilde{t}, \tilde{k}(t))$.
  - `compute_delta_derivative`: Hybrid $\Delta$-derivative operator combining reverse-mode automatic differentiation at right-dense nodes with non-local two-point difference quotients at right-scattered nodes.
  - `HybridTrainer`: Two-stage Adam $\to$ L-BFGS optimizer with quantitative adaptive switching criterion.
  - Classical time-scale baselines (`ts_euler_ivp`, `ts_rk4_hybrid_ivp`).
- `experiments/`:
  1. `exp1_hybrid_ablation.py`: Nonlinear logistic dynamic equation on a non-uniform hybrid time scale + 5-way optimizer-switching and topology-embedding ablation + Time-Scale Euler comparison.
  2. `exp2_quantum_scale.py`: Nonlinear $q$-Riccati equation on quantum time scales $q^{\mathbb{N}_0}$ ($q \in \{1.05, 1.10, 1.20, 1.40\}$) comparing $\mu$-weighted vs. unweighted collocation.
  3. `exp3_lotka_volterra_2d.py`: 2D coupled nonlinear Lotka--Volterra predator--prey system on a hybrid seasonal time scale vs. Time-Scale Euler and RK4.
  4. `exp4_stiff_3d_system.py`: 3D coupled nonlinear stiff reaction system on a hybrid time scale demonstrating stability beyond the explicit Euler CFL threshold.
  5. `exp5_nonlinear_bvp.py`: Second-order nonlinear two-point BVP on a hybrid time scale solved globally with hard Dirichlet boundary constraints vs. Newton--Finite-Difference.
  6. `generate_figures.py`: Reproduces all publication figures in `figures/` and `results/summary_all_benchmarks.csv`.

## Quick Start

```bash
pip install -r requirements.txt
python3 run_all.py
```

All random seeds are fixed (`seed = 42`) and single-threaded CPU execution (`torch.set_num_threads(1)`) is enforced for deterministic reproducibility. All saved numerical outputs reside in `results/` and figures in `figures/`.
