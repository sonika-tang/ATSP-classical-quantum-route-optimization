"""Print and export the toy QAOA circuit diagrams (nothing here changes the solver).

Run with:  python -m atsp.qaoa.draw_circuits                 (p = 1 and 2, with optimization)
           python -m atsp.qaoa.draw_circuits --no-optimize   (unbound circuits only)

For each depth p, results/circuits/ receives
    qaoa_toy_p{p}_logical.png      unbound ansatz (h, rz, rzz, rx) before transpilation
    qaoa_toy_p{p}_transpiled.png   unbound circuit from circuit.build_qaoa_circuit (BASIS_GATES)
    qaoa_toy_p{p}_optimized.png    logical ansatz bound to the best angles found by COBYLA

As in circuit.py, the circuits use cost_op / scale, so a displayed gamma is the SCALED angle.
PNG export needs pylatexenc (pip install pylatexenc), which Qiskit's "mpl" drawer requires.
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp

from atsp.core import RESULTS_DIR, TOY_MATRIX_PATH, load_matrix
from atsp.qaoa.circuit import (
    build_qaoa_ansatz,
    circuit_resources_with_gate_counts,
    transpile_to_basis,
)
from atsp.qaoa.optimizer import optimize
from atsp.qaoa.qiskit_operator import build_cost_hamiltonian

CIRCUITS_DIR = RESULTS_DIR / "circuits"
TEXT_FOLD = 120  # characters per line of the text diagram
MPL_FOLD = 30  # gate columns per row of the PNG


def build_circuits(
    cost_op: SparsePauliOp, reps: int
) -> tuple[QuantumCircuit, QuantumCircuit]:
    """(logical, transpiled) unbound circuits for `reps` layers.

    Same steps as circuit.build_qaoa_circuit, keeping the logical ansatz as well.
    """
    logical, _ = build_qaoa_ansatz(cost_op, reps)
    return logical, transpile_to_basis(logical)


def bind_params_by_name(
    target: QuantumCircuit, source: QuantumCircuit, params: np.ndarray
) -> QuantumCircuit:
    """Bind params, given in source.parameters order (betas, then gammas), to target.

    Values are matched by parameter name, so no parameter order is assumed for target.
    """
    names = [parameter.name for parameter in source.parameters]
    if {parameter.name for parameter in target.parameters} != set(names):
        raise ValueError("The circuits do not have the same parameters.")
    values = dict(zip(names, map(float, params), strict=True))
    return target.assign_parameters(values)


def print_statistics(title: str, circuit: QuantumCircuit) -> None:
    """Print qubit count, depth and gate counts."""
    r = circuit_resources_with_gate_counts(circuit)
    counts = ", ".join(f"{gate}={n}" for gate, n in sorted(r["gate_counts"].items()))
    print(
        f"{title}: qubits={r['qubits']} depth={r['depth']} gates={r['gates']} ({counts})"
    )


def save_diagram(circuit: QuantumCircuit, path: Path) -> None:
    """Save circuit.draw(output="mpl") as a PNG (an existing file is replaced)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    figure = circuit.draw(output="mpl", fold=MPL_FOLD)
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    print("Saved:", path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Export the toy QAOA circuit diagrams."
    )
    parser.add_argument("--reps", type=int, nargs="+", default=[1, 2], help="depths p")
    parser.add_argument(
        "--no-optimize", action="store_true", help="skip bound diagrams"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--restarts", type=int, default=3)
    parser.add_argument("--maxiter", type=int, default=100)
    args = parser.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(
            encoding="utf-8"
        )  # diagrams use characters outside cp1252
    plt.switch_backend("Agg")  # files only, no window

    cost_op = build_cost_hamiltonian(load_matrix(TOY_MATRIX_PATH))
    for p in args.reps:
        logical, transpiled = build_circuits(cost_op, p)
        prefix = f"qaoa_toy_p{p}"

        print(f"\n===== p = {p}: logical circuit =====")
        print(logical.draw(output="text", fold=TEXT_FOLD))
        print_statistics("logical", logical)
        print_statistics("transpiled", transpiled)
        save_diagram(logical, CIRCUITS_DIR / f"{prefix}_logical.png")
        save_diagram(transpiled, CIRCUITS_DIR / f"{prefix}_transpiled.png")

        if args.no_optimize:
            continue
        result = optimize(
            transpiled,
            cost_op,
            restarts=args.restarts,
            maxiter=args.maxiter,
            seed=args.seed,
        )
        bound = bind_params_by_name(logical, transpiled, result.best_params)
        print(f"optimized (seed {args.seed}): energy={result.best_energy:.4f}")
        for parameter, value in zip(transpiled.parameters, result.best_params):
            print(f"  {parameter.name} = {value:.6f}")
        print_statistics("optimized", bound)
        save_diagram(bound, CIRCUITS_DIR / f"{prefix}_optimized.png")


if __name__ == "__main__":
    main()
