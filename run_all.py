"""Run all verified benchmarks and regenerate all publication figures."""
from experiments.exp1_hybrid_ablation import run_exp1
from experiments.exp2_quantum_scale import run_exp2
from experiments.exp3_lotka_volterra_2d import run_exp3
from experiments.exp4_stiff_3d_system import run_exp4
from experiments.exp5_nonlinear_bvp import run_exp5
from experiments.generate_figures import (
    make_fig1_schematic, make_fig2_exp1, make_fig3_exp2,
    make_fig4_exp3, make_fig5_exp4, make_fig6_exp5, export_summary_csv,
)

if __name__ == "__main__":
    run_exp1()
    run_exp2()
    run_exp3()
    run_exp4()
    run_exp5()
    make_fig1_schematic()
    make_fig2_exp1()
    make_fig3_exp2()
    make_fig4_exp3()
    make_fig5_exp4()
    make_fig6_exp5()
    export_summary_csv()
    print("\nAll experiments and figures completed successfully.")
