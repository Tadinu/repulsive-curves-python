from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.sparse import bmat, csc_matrix
from scipy.sparse.linalg import spsolve

from repulsive_curves.curve import Curve
from repulsive_curves.energies import Energy


def _flatten_blocked(points: np.ndarray) -> np.ndarray:
    """
    Convert (n,3) points to blocked vector of length 3n:
        [x_0,...,x_{n-1}, y_0,...,y_{n-1}, z_0,...,z_{n-1}]
    """
    return points.T.reshape(-1)


def _unflatten_blocked(q: np.ndarray) -> np.ndarray:
    """
    Inverse of _flatten_blocked(). Expects FLAT (3n,) vector (1 dimensional)
    """
    n = q.size // 3
    return q.reshape(3, n).T


@dataclass
class StepResult:
    energy_prev: float
    L2_norm: float
    converged: bool
    g_proj: np.ndarray


@dataclass
class Stepper:
    """
    One projected-descent stepper.

    Notes
    -----
    - The inner product matrix A is frozen at the outer iterate during the line search /
      Newton feasibility correction.
    - The curve is mutated in place only after a step is accepted.
      During line search / Newton correction, points are temporarily changed and then restored.
    """
    energy: Energy

    stop_tol: float = 1e-4
    constraint_tol: float = 1e-4

    armijo_alpha: float = 1e-4
    backtrack_beta: float = 0.5

    max_backtracks: int = 100
    max_newton_iters: int = 10

    def step(self, curve: Curve, Abar: csc_matrix, out_of_time: bool) -> StepResult:
        """
        Perform one full outer iteration, mutating `curve` in place if successful.
        """
        points0 = np.asarray(curve.points, dtype=float).copy()

        energy_prev, raw_grad = self.energy.value_and_grad(curve)
        grad_flat = _flatten_blocked(raw_grad)

        g_proj = self._projected_gradient(curve, grad_flat, Abar)
        L2_norm = curve.matrices.L2_norm(g_proj)

        if L2_norm < self.stop_tol:
            return StepResult(
                energy_prev=energy_prev,
                L2_norm=L2_norm,
                converged=True,
                g_proj=g_proj
            )

        if out_of_time:
            return StepResult(
                energy_prev=energy_prev,
                L2_norm=L2_norm,
                converged=False,
                g_proj=g_proj
            )

        norm = np.linalg.norm(g_proj)
        direction = g_proj / max(norm, 1e-12)

        q0 = _flatten_blocked(points0)

        q_next = self._constraint_projected_line_search(
            curve=curve,
            points0=points0,
            q0=q0,
            direction=direction,
            grad_flat=grad_flat,
            energy_prev=energy_prev,
            Abar=Abar,
        )

        curve.points = _unflatten_blocked(q_next)

        return StepResult(
            energy_prev=energy_prev,
            L2_norm=L2_norm,
            converged=False,
            g_proj=g_proj
        )

    def _projected_gradient(
        self,
        curve: Curve,
        grad_flat: np.ndarray,
        Abar: csc_matrix,
    ) -> np.ndarray:
        """
        Solve
            [ A   C^T ] [g] = [grad]
            [ C    0  ] [λ]   [  0  ]
        at the current curve.
        """
        C = curve.constraints.jacobian()

        zeros = csc_matrix((C.shape[0], C.shape[0]))
        kkt_mat = bmat([
            [Abar,   C.T],
            [C,   zeros  ],
        ], format="csc")

        rhs = np.concatenate([grad_flat, np.zeros(C.shape[0], dtype=float)])
        sol = np.asarray(spsolve(kkt_mat, rhs), dtype=float).reshape(-1)

        if not np.all(np.isfinite(sol)):
            raise ValueError("Stepper._projected_gradient(): non-finite KKT solution.")

        return sol[:grad_flat.size]

    def _constraint_projected_line_search(
        self,
        curve: Curve,
        points0: np.ndarray,
        q0: np.ndarray,
        direction: np.ndarray,
        grad_flat: np.ndarray,
        energy_prev: float,
        Abar: csc_matrix,
    ) -> np.ndarray:
        """
        Backtracking line search with Newton constraint projection.
        """
        tau = 1.0

        # Tangent search direction
        p = -direction
        slope = float(np.dot(grad_flat, p))

        if slope > 0.0:
            raise ValueError(
                "Stepper._constraint_projected_line_search(): projected direction is not a descent direction."
            )

        for _ in range(self.max_backtracks):
            q_trial = q0 + tau * p
            q_trial = self._constraint_projection(curve, points0, q_trial, Abar)

            Etrial = self._energy_at_q(curve, points0, q_trial)

            if Etrial <= energy_prev + self.armijo_alpha * tau * slope:
                print(f"Line search accepted with tau={tau:.3e}, Etrial={Etrial:.6e}")
                return q_trial

            tau *= self.backtrack_beta

        raise ValueError("Stepper._constraint_projected_line_search(): line search failed.")

    def _constraint_projection(
        self,
        curve: Curve,
        points0: np.ndarray,
        q_init: np.ndarray,
        Abar: csc_matrix,
    ) -> np.ndarray:
        """
        Newton correction onto the constraint set, using frozen Abar.
        The curve is temporarily moved to each trial point, then restored.
        """
        q = np.asarray(q_init, dtype=float).copy()

        for _ in range(self.max_newton_iters):
            curve.points = _unflatten_blocked(q)

            Phi = np.asarray(curve.constraints.phi(), dtype=float).reshape(-1)
            if np.linalg.norm(Phi) < self.constraint_tol:
                curve.points = points0
                return q

            C = curve.constraints.jacobian()

            zeros = csc_matrix((C.shape[0], C.shape[0]))
            kkt_mat = bmat([
                [Abar,    C.T],
                [C,    zeros ],
            ], format="csc")

            rhs = np.concatenate([np.zeros(q.size, dtype=float), -Phi])
            sol = np.asarray(spsolve(kkt_mat, rhs), dtype=float).reshape(-1)

            if not np.all(np.isfinite(sol)):
                raise ValueError("Stepper._constraint_projection(): non-finite Newton correction.")

            xcorr = sol[:q.size]
            q += xcorr

        raise ValueError("Stepper._constraint_projection(): Newton projection failed.")

    def _energy_at_q(
        self,
        curve: Curve,
        points0: np.ndarray,
        q: np.ndarray,
    ) -> float:
        """
        Temporarily move the curve to q, evaluate energy, then restore.
        """
        curve.points = _unflatten_blocked(q)
        tmp = self.energy.value(curve)
        curve.points = points0
        return tmp


@dataclass
class GradientFlow:
    stepper: Stepper
    T: int = 100
    verbose: bool = True

    def generate_traj(self, curve: Curve, Abar: csc_matrix) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Run the flow on THIS SAME curve object, mutating it in place.

        If you do not want the input curve mutated, pass curve.copy() instead.
        """
        n = curve.connectivity.n
        out_of_time = False
        traj = np.empty((self.T + 1, n, 3), dtype=curve.points.dtype)
        grads = np.empty((self.T + 1, n, 3), dtype=curve.points.dtype)
        energies = np.empty(self.T + 1, dtype=np.float64)
        times = np.empty(self.T, dtype=np.float64)

        for i in range(0, self.T + 1):
            traj[i] = curve.points.copy()

            if i == self.T:
                out_of_time = True

            t0 = perf_counter()
            result = self.stepper.step(curve, Abar, out_of_time)
            elapsed = perf_counter() - t0

            energies[i] = result.energy_prev
            grads[i] = _unflatten_blocked(result.g_proj)

            if not result.converged and not out_of_time:
                times[i] = elapsed

            if self.verbose:
                if result.converged:
                    print(f"Converged at iterate {i} — ", end="")
                else:
                    print(f"Iterate {i}/{self.T} — ", end="")

                print(f"E = {result.energy_prev:.6e}, ||g||_L2 = {result.L2_norm:.6e}")

            if result.converged:
                return traj[:i + 1], energies[:i + 1], grads[:i + 1], times[:i], result.converged

        return traj, energies, grads, times, result.converged