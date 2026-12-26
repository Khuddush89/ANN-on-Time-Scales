"""Artificial Neural Network Solvers for Dynamic Equations on Time Scales."""
from .timescales import TimeScaleGrid, make_hybrid_grid, make_quantum_grid, make_harmonic_grid
from .solver import TimeScaleMLP, HybridTrainer, compute_delta_derivative, ts_euler_ivp, ts_rk4_hybrid_ivp
