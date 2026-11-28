"""A small container for a QUBO polynomial (no Qiskit, plain Python).

A QUBO (Quadratic Unconstrained Binary Optimization) objective over binary variables
x_0 .. x_{N-1} is stored in the form

    Q(x) = c + sum_i a_i x_i + sum_{i<j} b_ij x_i x_j

- ``constant``  is c (the offset; it must never be dropped, otherwise energies shift).
- ``linear``    maps i -> a_i.
- ``quadratic`` maps (i, j) with i < j -> b_ij. Each unordered pair is stored exactly once.

Every ``add_*`` method ACCUMULATES (``+=``), so several mathematical terms that hit the same
variable or pair add up instead of overwriting each other. A "quadratic" term x_i * x_i is
folded into the linear coefficient, because x_i^2 = x_i for binary x_i.
"""

from dataclasses import dataclass, field


@dataclass
class QUBO:
    """Coefficients of Q(x) = c + sum_i a_i x_i + sum_{i<j} b_ij x_i x_j.

    Attributes:
        num_variables: Number of binary variables N (9 for the toy ATSP).
        constant: The constant offset c.
        linear: {i: a_i}.
        quadratic: {(i, j): b_ij} with i < j.
        penalty_weight: The lambda used to build it, or None for a pure cost/penalty part.
    """

    num_variables: int
    constant: float = 0.0
    linear: dict[int, float] = field(default_factory=dict)
    quadratic: dict[tuple[int, int], float] = field(default_factory=dict)
    penalty_weight: float | None = None

    def _check_index(self, i: int) -> None:
        if not 0 <= i < self.num_variables:
            raise ValueError(
                f"Variable index {i} is outside 0..{self.num_variables - 1}."
            )

    def add_constant(self, value: float) -> None:
        """c += value."""
        self.constant += float(value)

    def add_linear(self, i: int, value: float) -> None:
        """a_i += value."""
        self._check_index(i)
        self.linear[i] = self.linear.get(i, 0.0) + float(value)

    def add_quadratic(self, i: int, j: int, value: float) -> None:
        """Add value * x_i * x_j.

        The pair is stored once as (min, max), so x_i x_j and x_j x_i land in the same
        coefficient (no double counting). For i == j the term is x_i^2 = x_i, a linear term.
        """
        self._check_index(i)
        self._check_index(j)
        if i == j:
            self.add_linear(i, value)
            return
        pair = (i, j) if i < j else (j, i)
        self.quadratic[pair] = self.quadratic.get(pair, 0.0) + float(value)

    def add_qubo(self, other: "QUBO", weight: float = 1.0) -> None:
        """self += weight * other (coefficient by coefficient)."""
        if other.num_variables != self.num_variables:
            raise ValueError(
                f"Cannot add a QUBO with {other.num_variables} variables "
                f"to one with {self.num_variables}."
            )
        self.add_constant(weight * other.constant)
        for i, value in other.linear.items():
            self.add_linear(i, weight * value)
        for (i, j), value in other.quadratic.items():
            self.add_quadratic(i, j, weight * value)
