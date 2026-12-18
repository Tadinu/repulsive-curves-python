"""Online (warm-started, one-step-at-a-time) curve planners."""
from __future__ import annotations

import numpy as np
import torch
import warp as wp
from scipy.sparse.linalg import splu

from repulsive_curves.curve import Curve
from repulsive_curves.energies import Energy, TangentPointKernel
from repulsive_curves.gradient_descent import Stepper, _flatten_blocked, _unflatten_blocked
from repulsive_curves.utils.warp_utils import wp_get_closest_points_to_mesh


def segment_distance(p1, q1, p2, q2):
    """Distance between segments [p1,q1] and [p2,q2], vectorized over rows."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e = (d1 * d1).sum(1), (d2 * d2).sum(1)
    b, c, f = (d1 * d2).sum(1), (d1 * r).sum(1), (d2 * r).sum(1)
    den = a * e - b * b
    s = np.where(den > 1e-12, np.clip((b * f - c * e) / np.maximum(den, 1e-12), 0, 1), 0.0)
    t = (b * s + f) / e
    s = np.where(t < 0, np.clip(-c / a, 0, 1), s)
    s = np.where(t > 1, np.clip((b - c) / a, 0, 1), s)
    t = np.clip(t, 0, 1)
    return np.linalg.norm(r + d1 * s[:, None] - d2 * t[:, None], axis=1)


class KnotRepulsor(Stepper):
    """
    Tangent-point energy, H1 projected gradient, fixed edge lengths and barycenter
    (the repo's Stepper), with a line search suited to an online loop: it never
    raises, and it caps the step so the knot cannot pass through itself.
    """

    def __init__(self, points: np.ndarray):
        super().__init__(energy=Energy(TangentPointKernel()), constraint_tol=1e-6)
        self.curve = Curve(points, closed=True)
        self.A = self.curve.matrices.vector_stiffness_matrix()  # H1 metric
        self.tau = 0.1
        self.value = self.energy.value(self.curve)
        self.grad_norm = np.inf

    def min_distance(self, points=None) -> float:
        """Smallest distance between edges that do not share a vertex."""
        P = self.curve.points if points is None else points
        E = self.curve.connectivity.edges
        I, J = self.curve.connectivity.nonadj_edge_pairs.T
        return float(segment_distance(P[E[I, 0]], P[E[I, 1]], P[E[J, 0]], P[E[J, 1]]).min())

    @property
    def edge_energy(self) -> np.ndarray:
        """Each edge's share of the tangent-point energy (sums to the total)."""
        with torch.no_grad():
            P = torch.as_tensor(self.curve.points, dtype=torch.float64)
            self.energy._ensure_torch_connectivity(self.curve)
            edges, pairs = self.energy._edges_torch, self.energy._pairs_torch
            L = self.energy._edge_lengths_torch(P, edges)
            values = self.energy.kernel.pair_values(P, edges, pairs) * L[pairs[:, 0]] * L[pairs[:, 1]]
            share = torch.zeros(len(edges), dtype=P.dtype)
            share.index_add_(0, pairs[:, 0], 0.5 * values)  # half of each pair to each edge
            share.index_add_(0, pairs[:, 1], 0.5 * values)
        return share.numpy()

    def iterate(self) -> bool:
        points0 = self.curve.points.copy()
        E0, grad = self.energy.value_and_grad(self.curve)
        grad = _flatten_blocked(grad)
        g = self._projected_gradient(self.curve, grad, self.A)
        self.value, self.grad_norm = E0, self.curve.matrices.L2_norm(g)
        if self.grad_norm < self.stop_tol:
            return False

        p = -g / max(np.linalg.norm(g), 1e-12)
        q0 = _flatten_blocked(points0)
        # If no vertex moves more than 0.45 * d_min, two edges d_min apart cannot cross.
        cap = 0.45 * self.min_distance()
        tau = min(2.0 * self.tau, 0.02)  # small, so the motion is watchable

        for _ in range(30):
            try:
                q = self._constraint_projection(self.curve, points0, q0 + tau * p, self.A)
            except ValueError:
                self.curve.points = points0  # Stepper leaves the trial point behind on failure
                tau *= 0.5
                continue
            trial = _unflatten_blocked(q)
            if np.linalg.norm(trial - points0, axis=1).max() <= cap:
                E1 = self._energy_at_q(self.curve, points0, q)
                if E1 <= E0 + self.armijo_alpha * tau * float(grad @ p):
                    self.curve.points = trial
                    self.value, self.tau = E1, tau
                    return True
            tau *= 0.5
        return False


class LineRepulsor:
    """
    Open line with pinned ends, pushed away from a triangle-mesh obstacle.

    E = obstacle penalty + stretch + bending, descended along the Sobolev (H1)
    gradient g solving  K_ff g_f = dE/dx_f,  K = the repo's curve stiffness matrix.

    The mesh must be watertight (the inside/outside sign comes from ray parity).
    It is never modified: to move the obstacle, call set_obstacle_pose().

    Edge lengths are soft here: a straight line with pinned ends and hard
    lengths is taut and could not bend at all.
    """

    def __init__(self, mesh: wp.Mesh = None, n=41, start=(0.1, 0.1, 0.1), end=(0.5, 0.5, 0.5),
                 tube=0.012, margin=0.05, w_obs=20.0, w_stretch=1.0, w_bend=2e-4,
                 samples_per_segment=5):
        self.mesh, self.tube, self.margin = mesh, tube, margin
        self.samples = samples_per_segment
        self.w_obs, self.w_stretch, self.w_bend = w_obs, w_stretch, w_bend
        self.rotation, self.translation = np.eye(3), np.zeros(3)
        self.tau = 1.0
        self.value = 0.0
        self.grad_norm = np.inf
        self.init_curve(start, end, n)

    def init_curve(self, start: np.ndarray, end: np.ndarray, n: int):
        start, end = np.asarray(start, dtype=np.float64), np.asarray(end, dtype=np.float64)
        self.curve = Curve(np.linspace(start, end, n), closed=False)
        self.h = float(np.linalg.norm(end - start)) / (n - 1)  # rest length of one edge
        K = self.curve.matrices.scalar_stiffness_matrix().tocsc()  # frozen at the straight line
        self.solve = splu(K[1:-1, 1:-1].tocsc()).solve  # Dirichlet ends

    def set_obstacle_pose(self, rotation: np.ndarray, translation: np.ndarray) -> None:
        """Rigid motion of the obstacle relative to the mesh as built: x = R x_mesh + t."""
        self.rotation = np.array(rotation, dtype=np.float64).reshape(3, 3)
        self.translation = np.array(translation, dtype=np.float64)

    def signed_distance(self, points: np.ndarray):
        """Signed distance (< 0 inside) and its gradient at world points (m, 3)."""
        local = (points - self.translation) @ self.rotation  # R^T (x - t)
        _, dist, grad = wp_get_closest_points_to_mesh(
            np.ascontiguousarray(local, dtype=np.float32), self.mesh, self.mesh.device)
        return dist.reshape(-1).astype(np.float64), grad.reshape(-1, 3).astype(np.float64) @ self.rotation.T

    def _segment_distances(self, P: torch.Tensor, samples: int) -> torch.Tensor:
        """Differentiable tube-to-mesh gap per edge: the minimum over points sampled on it."""
        s = torch.linspace(0, 1, samples, device=P.device, dtype=P.dtype)[None, :, None]
        x = P[:-1, None, :] + s * (P[1:] - P[:-1])[:, None, :]  # (edges, samples, 3)
        x0 = x.detach()
        dist, grad = self.signed_distance(x0.reshape(-1, 3).cpu().numpy())
        dist = torch.as_tensor(dist, device=x.device).reshape(x.shape[:2])
        grad = torch.as_tensor(grad, device=x.device).reshape(x.shape)
        # value from Warp, derivative from the SDF gradient (first-order expansion)
        return (dist + ((x - x0) * grad).sum(-1)).amin(dim=1) - self.tube

    def _edge_energy(self, P: torch.Tensor) -> torch.Tensor:
        length = torch.linalg.norm(P[1:] - P[:-1], dim=1)
        pen = torch.relu(self.margin - self._segment_distances(P, self.samples)) / self.margin
        obstacle = self.w_obs * self.h * pen ** 2
        stretch = self.w_stretch * (length - self.h) ** 2 / self.h
        bend = self.w_bend * ((P[2:] - 2 * P[1:-1] + P[:-2]) ** 2).sum(1) / self.h ** 3
        # bending lives on interior vertices: half to the edge on each side
        zero = bend.new_zeros(1)
        bend = 0.5 * (torch.cat((zero, bend)) + torch.cat((bend, zero)))
        return obstacle + stretch + bend

    def _energy(self, P: torch.Tensor) -> torch.Tensor:
        return self._edge_energy(P).sum()

    @property
    def edge_energy(self) -> np.ndarray:
        """Each edge's share of the energy at the current points and obstacle pose."""
        with torch.no_grad():
            return self._edge_energy(torch.from_numpy(self.curve.points)).numpy()

    @property
    def clearance(self) -> float:
        """Smallest surface-to-surface gap between line and mesh (< 0: overlap)."""
        with torch.no_grad():
            return float(self._segment_distances(torch.from_numpy(self.curve.points), 4 * self.samples).min())

    def iterate(self) -> bool:
        P = torch.tensor(self.curve.points, requires_grad=True)
        E0 = self._energy(P)
        E0.backward()
        grad = P.grad.cpu().numpy()[1:-1]
        g = self.solve(grad)
        slope = float((grad * g).sum())
        self.value, self.grad_norm = E0.item(), np.sqrt(max(slope, 0.0))
        if self.grad_norm < 1e-6:
            return False

        tau = min(2.0 * self.tau, 1.0)
        # never move a vertex more than half the tube radius + margin per iteration
        tau = min(tau, 0.5 * (self.tube + self.margin) / max(np.linalg.norm(g, axis=1).max(), 1e-12))
        for _ in range(30):
            trial = self.curve.points.copy()
            trial[1:-1] -= tau * g
            with torch.no_grad():
                E1 = self._energy(torch.from_numpy(trial)).item()
            if E1 <= self.value - 1e-4 * tau * slope:
                self.curve.points = trial
                self.value, self.tau = E1, tau
                return True
            tau *= 0.5
        return False
