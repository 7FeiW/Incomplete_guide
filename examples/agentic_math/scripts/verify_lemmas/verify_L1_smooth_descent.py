#!/usr/bin/env python3
"""Layer 1 verification for the L-smooth one-step gradient descent lemma.

Lemma Statement
---------------
Given an L-smooth function f : R^d -> R (with L > 0) and step size eta > 0,
one gradient step x^+ = x - eta * grad f(x) satisfies:

    f(x^+) <= f(x) - eta * (1 - L * eta / 2) * ||grad f(x)||_2^2.

Prerequisites
-------------
- Required: numpy (for randomized numerical counterexample search)
- Optional: sympy (for exact symbolic verification; skipped if not installed)

How to Run
----------
From the repository root:
    python3 examples/agentic_math/scripts/verify_lemmas/verify_L1_smooth_descent.py

Or from examples/agentic_math/:
    python3 scripts/verify_lemmas/verify_L1_smooth_descent.py

Caveat
------
PASS covers only the sampled quadratics. A positive 1D residual is rechecked
exactly on the represented inputs. Only a valid exact violation qualifies as
CONFIRMED_COUNTEREXAMPLE. A larger-dimensional residual above the screening
threshold remains SUSPECTED_COUNTEREXAMPLE pending an independent check of
the spectral bound and arithmetic. Both findings exit nonzero.
"""

from __future__ import annotations

import math
import sys
from fractions import Fraction

SEED = 42
NUM_TRIALS = 2000
RTOL = 64 * sys.float_info.epsilon


def run_symbolic_check() -> bool:
    """Verify the exact 1D quadratic residual identity using SymPy if available.

    For f(x) = (1/2) * a * x^2 + b * x with -L <= a <= L and x^+ = x - eta * f'(x),
    check that:
        f(x) - f(x^+) - eta * (1 - L * eta / 2) * (f'(x))^2
            = (1/2) * eta^2 * (L - a) * (f'(x))^2 >= 0.

    Returns True if the symbolic check passed or was skipped cleanly, False if it failed.
    """
    try:
        import sympy as sp
    except ImportError:
        print("[Symbolic check] SKIPPED: 'sympy' is not installed.")
        return True

    x, a, b, L, eta = sp.symbols("x a b L eta", real=True)

    f = sp.Rational(1, 2) * a * x**2 + b * x
    grad_f = sp.diff(f, x)
    x_plus = x - eta * grad_f
    f_plus = f.subs(x, x_plus)

    lhs = f - f_plus - eta * (1 - L * eta / 2) * grad_f**2
    rhs = sp.Rational(1, 2) * eta**2 * (L - a) * grad_f**2
    diff = sp.simplify(lhs - rhs)

    if diff != 0:
        print(f"[Symbolic check] FAILED: lhs - rhs = {diff}")
        return False

    # Verify non-negativity under -L <= a <= L (so gap = L - a >= 0) for real x, b, eta.
    gap = sp.Symbol("gap", nonnegative=True)
    rhs_factored = sp.Rational(1, 2) * eta**2 * gap * grad_f**2
    if sp.simplify(rhs.subs(L, a + gap) - rhs_factored) != 0:
        print("[Symbolic check] FAILED: factored residual mismatch.")
        return False
    if not (
        gap.is_nonnegative
        and (eta**2).is_nonnegative
        and (grad_f**2).is_nonnegative
    ):
        print("[Symbolic check] FAILED: could not verify non-negative factors.")
        return False

    print(
        "[Symbolic check] PASSED: exact 1D quadratic residual equals "
        "(1/2) * eta^2 * (L - a) * (f'(x))^2 >= 0 for -L <= a <= L."
    )
    return True


def _recheck_1d(a: float, b: float, x: float, L: float, eta: float) -> str:
    """Recompute the original inequality using exact binary input values."""
    a, b, x, L, eta = (Fraction(float(v)) for v in (a, b, x, L, eta))
    if L <= 0 or eta <= 0 or abs(a) > L:
        raise ValueError("Invalid 1D case: require L > 0, eta > 0 and |a| <= L")

    def f(t):
        return a * t**2 / 2 + b * t

    grad = a * x + b
    if f(x - eta * grad) > f(x) - eta * (1 - L * eta / 2) * grad**2:
        return "CONFIRMED_COUNTEREXAMPLE"
    return "PASS"


def _check_quadratic_case(
    A: "np.ndarray",
    b: "np.ndarray",
    x: "np.ndarray",
    L: float,
    eta: float,
    rtol: float,
) -> tuple[str, float]:
    """Evaluate the descent inequality on f(x) = 0.5 * x^T A x + b^T x.

    Return the classification and the raw floating-point residual.
    """
    grad = A @ x + b
    grad_norm_sq = float(grad @ grad)
    x_plus = x - eta * grad

    fx = 0.5 * float(x @ (A @ x)) + float(b @ x)
    fx_plus = 0.5 * float(x_plus @ (A @ x_plus)) + float(b @ x_plus)

    decrease = eta * (1.0 - 0.5 * L * eta) * grad_norm_sq
    violation = fx_plus - (fx - decrease)
    if not math.isfinite(violation):
        raise ArithmeticError("Nonfinite residual. Check the input scale.")
    if violation > 0 and len(x) == 1:
        return _recheck_1d(A[0, 0], b[0], x[0], L, eta), violation

    # Screening heuristic only. Include the terms before subtraction.
    scale = max(abs(fx), abs(fx_plus), abs(decrease))
    if violation > rtol * scale:
        return "SUSPECTED_COUNTEREXAMPLE", violation
    return "PASS", violation


def run_numerical_search(
    seed: int = SEED,
    num_trials: int = NUM_TRIALS,
    rtol: float = RTOL,
) -> bool:
    """Search for numerical counterexamples on L-smooth quadratics.

    Tests explicit boundary cases (a = L, eta = 2/L) and randomized trials across
    dimensions, smoothness constants L, step sizes eta, and symmetric matrices A
    with spectral norm ||A||_2 <= L.
    """
    import numpy as np

    if not math.isfinite(rtol) or rtol < 0:
        raise ValueError("rtol must be finite and nonnegative")
    rng = np.random.default_rng(seed)
    max_violation = float("-inf")

    # 1. Deterministic 1D boundary cases: a = L, a = -L, a = 0, and eta = 2 / L.
    boundary_cases = [
        # (description, A, b, x, L, eta)
        ("1D roundoff regression", np.array([[2.5]]), np.array([1.3]), np.array([1000.1]), 2.5, 0.8),
        ("1D boundary: a = L, eta = 2/L", np.array([[2.5]]), np.array([1.3]), np.array([-0.7]), 2.5, 2.0 / 2.5),
        ("1D boundary: a = L, eta = 1/L", np.array([[4.0]]), np.array([-2.0]), np.array([1.5]), 4.0, 1.0 / 4.0),
        ("1D boundary: a = -L, eta = 2/L", np.array([[-3.0]]), np.array([0.5]), np.array([2.0]), 3.0, 2.0 / 3.0),
        ("1D boundary: a = 0, eta = 2/L", np.array([[0.0]]), np.array([1.5]), np.array([0.8]), 1.5, 2.0 / 1.5),
    ]

    for desc, A, b, x, L, eta in boundary_cases:
        status, violation = _check_quadratic_case(A, b, x, L, eta, rtol)
        max_violation = max(max_violation, violation)
        if status != "PASS":
            print(f"[Numerical search] {status} in boundary case")
            print(f"  case={desc}, L={L}, eta={eta}, A={A}, b={b}, x={x}")
            print(f"  raw residual={violation:.3e}")
            return False

    # 2. Randomized trials across dimensions, L, eta, and symmetric A (||A||_2 <= L).
    dimensions = (1, 2, 5, 10, 20)
    for trial in range(num_trials):
        d = int(rng.choice(dimensions))
        L = float(10.0 ** rng.uniform(-2.0, 2.0))

        # Mix interior step sizes, exact boundary eta = 2/L, and eta > 2/L.
        mode = trial % 5
        if mode == 0:
            eta = 2.0 / L  # exact boundary where descent factor (1 - L*eta/2) = 0
        elif mode == 1:
            eta = float(rng.uniform(1e-8 / L, 2.0 / L))
        elif mode == 2:
            eta = 1.0 / L
        elif mode == 3:
            eta = float(rng.uniform(2.0 / L, 3.0 / L))
        else:
            eta = float(10.0 ** rng.uniform(-3.0, 0.5) / L)

        # Build symmetric A with ||A||_2 <= L; hit spectral boundary ||A||_2 = L periodically.
        if d == 1:
            a_val = L if (trial % 4 == 0) else float(rng.uniform(-L, L))
            A = np.array([[a_val]], dtype=float)
        else:
            M = rng.standard_normal((d, d))
            M = 0.5 * (M + M.T)
            spec_norm = float(np.max(np.abs(np.linalg.eigvalsh(M))))
            if spec_norm == 0.0:
                A = np.zeros((d, d), dtype=float)
            else:
                target_norm = L if (trial % 4 == 0) else float(rng.uniform(0.0, L))
                A = (target_norm / spec_norm) * M

        x = rng.standard_normal(d)
        b = rng.standard_normal(d)

        status, violation = _check_quadratic_case(A, b, x, L, eta, rtol)
        max_violation = max(max_violation, violation)
        if status != "PASS":
            print(f"[Numerical search] {status}")
            print(f"  trial={trial}, seed={seed}, d={d}, L={L}, eta={eta}")
            print(f"  x={x.tolist()}")
            print(f"  b={b.tolist()}")
            print(f"  A={A.tolist()}")
            print(f"  raw residual={violation:.3e}")
            return False

    print(
        f"[Numerical search] PASS for {len(boundary_cases)} boundary "
        f"+ {num_trials} random trials (seed={seed}, rtol={rtol:.1e}, "
        f"max raw residual={max_violation:.3e})."
    )
    return True


def main() -> int:
    """Run Layer 1 symbolic and numerical verification checks."""
    symbolic_ok = run_symbolic_check()

    try:
        import numpy as np  # noqa: F401
    except ImportError:
        print(
            "[Numerical search] ERROR: 'numpy' is required to run the numerical "
            "counterexample search. Install numpy and re-run.",
            file=sys.stderr,
        )
        return 1

    numerical_ok = run_numerical_search()
    return 0 if (symbolic_ok and numerical_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
