"""Print the real Grover circuit (Phnom Penh data, K from brute force) and save it as images.

Run with:  python -m atsp.grover.draw
The images in results/circuits/ need pylatexenc (pip install pylatexenc).
"""

from qiskit import QuantumCircuit, QuantumRegister

from atsp.core import PHNOM_PENH_MATRIX_PATH, RESULTS_DIR, load_matrix
from atsp.grover.oracle import threshold_oracle
from atsp.grover.solver import threshold, threshold_search


def inside(oracle: QuantumCircuit, box: str, **wires: int) -> QuantumCircuit:
    """The gates inside one box of the oracle, with named wires."""
    gate = next(step.operation for step in oracle.data if step.operation.name == box)
    circuit = QuantumCircuit(
        *(QuantumRegister(size, name) for name, size in wires.items())
    )
    return circuit.compose(gate.definition)


def circuits() -> dict[str, QuantumCircuit]:
    """The real oracle, the gates inside two of its boxes, and the whole Grover circuit."""
    matrix = load_matrix(PHNOM_PENH_MATRIX_PATH)
    K = threshold(matrix)
    oracle = threshold_oracle(matrix, K)
    cost = oracle.qregs[1].size
    return {
        "oracle": oracle,
        "oracle_city_check": inside(
            oracle, "each city once?", route=8, flag=4, valid=1
        ),
        "oracle_road": inside(oracle, "+ d(s1,s2)", stop1=2, stop2=2, cost=cost),
        "grover": threshold_search(matrix, K)[0],
    }


def main() -> None:
    folder = RESULTS_DIR / "circuits"
    folder.mkdir(exist_ok=True)
    for name, circuit in circuits().items():
        print(
            f"\n{name}: {circuit.num_qubits} qubits\n{circuit.draw('text', fold=250)}"
        )
        try:
            circuit.draw(
                "mpl", fold=-1, scale=0.8, filename=folder / f"real_{name}.png"
            )
        except ImportError as error:
            print("No image:", error)


if __name__ == "__main__":
    main()
