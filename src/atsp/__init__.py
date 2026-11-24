"""ATSP project: solve small Asymmetric TSP instances with brute force, QAOA and Grover.

Everything runs on a simulator (Qiskit Aer); no real quantum hardware is used.

Modules:
    atsp.core        shared helpers everyone uses (load_matrix, tour_cost, ...)
    atsp.data_fetch  build the real Phnom Penh distance matrix
    atsp.bruteforce  exact classical solver (the correctness reference)
    atsp.qaoa        QAOA solver (cost Hamiltonian + circuit/optimizer)
    atsp.grover      Grover threshold search (encoding, oracle, diffuser)
    atsp.eval        metrics for comparing the solvers
"""

__version__ = "0.1.0"
