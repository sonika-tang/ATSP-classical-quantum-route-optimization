"""Deprecated: renamed to atsp.qaoa.qubo_builder (it builds the classical QUBO, not a Hamiltonian).

This module only re-exports qubo_builder's names so existing imports keep working. The cost
Hamiltonian itself is atsp.qaoa.qiskit_operator.build_cost_hamiltonian.
"""

import warnings

from atsp.qaoa.qubo_builder import TOY_PENALTY_WEIGHT, build_qubo, calculate_qubo_energy

__all__ = ["TOY_PENALTY_WEIGHT", "build_qubo", "calculate_qubo_energy"]

warnings.warn(
    "atsp.qaoa.hamiltonian is deprecated; import from atsp.qaoa.qubo_builder instead.",
    DeprecationWarning,
    stacklevel=2,
)
