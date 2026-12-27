"""Online (warm-started, one-step-at-a-time) curve planners."""
from __future__ import annotations

import numpy as np
import torch
import warp as wp
from scipy.sparse import identity
from scipy.sparse.linalg import splu

from repulsive_curves.curve import Curve
from repulsive_curves.energies import Energy, TangentPointKernel
from repulsive_curves.gradient_descent import Stepper, _flatten_blocked, _unflatten_blocked
from repulsive_curves.utils.warp_utils import (wp_transform_from_mj, wp_geom_mesh_from_mj,
                                               wp_get_closest_points_to_mesh,
                                               wp_kernel_transform_mesh_points)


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


def geom_warn_if_open(wp_mesh: wp.Mesh):
    """The inside/outside test needs every edge to be shared by an even number of triangles."""
    points, faces = wp_mesh.points.numpy(), wp_mesh.indices.numpy().reshape(-1, 3)
    _, weld = np.unique(points.round(6), axis=0, return_inverse=True)  # merge duplicated vertices
    faces = weld.reshape(-1)[faces]
    edges = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    _, count = np.unique(edges, axis=0, return_counts=True)
    if (count % 2).any():
        print(f"WARNING: wp_mesh is not watertight ({(count % 2).sum()} open edges); "
              "inside/outside signs may be wrong")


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

    Edge lengths are soft here: a straight line with pinned ends and hard
    lengths is taut and could not bend at all.

    Recovery: the obstacle penalty pushes each sample to its *nearest* surface,
    which can leave the line stuck through a thin wall. If the overlap lasts for
    `patience` iterations, one shared exit direction is chosen for the whole
    colliding span, and the line is pulled that way (still by H1 descent, and
    passing through the obstacle) until it is clear.
    """

    def __init__(self, model: mj.MjModel, data: mj.MjData, obstacle_name: str,
                 n=41, start=(0.1, 0.1, 0.1), end=(0.5, 0.5, 0.5),
                 tube=0.012, margin=0.05, w_obs=20.0, w_stretch=1.0, w_bend=2e-4,
                 samples_per_segment=5, recovery=True, patience=30, w_recover=200.0,
                 device: str = "cuda"):
        self.model, self.data = model, data
        self.device = device
        self.obstacle_name = obstacle_name
        # NOTE: This is the original mesh (though loaded with points into world frame), BUT when the owner object moves
        # through space in the scene, its points do not get automatically reflected!
        # So for `wp_get_closest_points_to_mesh()` query, one may need to call `wp_kernel_transform_mesh_points()`,
        # which takes overhead and heavy, despite being written in warp!
        # -> So to avoid it, instead, transform global points back by an offset equivalent to how `obstacle_mesh` has moved away from its original one!
        self.obstacle_mesh = wp_geom_mesh_from_mj(model, data, obstacle_name, device)
        geom_warn_if_open(self.obstacle_mesh)
        self.obstacle_geom = self.data.geom(self.obstacle_name)
        self.obstacle_x0, self.obstacle_R0 = (self.obstacle_geom.xpos.copy(),
                                              self.obstacle_geom.xmat.reshape(3, 3).copy())
        self.update_obstacle_transform()
        self.tube, self.margin = tube, margin
        self.samples = samples_per_segment
        self.w_obs, self.w_stretch, self.w_bend = w_obs, w_stretch, w_bend
        self.obstacle_rot, self.obstacle_trans = np.eye(3), np.zeros(3)
        self.tau = 1.0
        self.value = 0.0
        self.grad_norm = np.inf
        self.recovery, self.patience, self.w_recover = recovery, patience, w_recover
        self.target = None  # set while recovering
        self.stuck = 0
        self.init_curve(start, end, n)

    def init_curve(self, start: np.ndarray, end: np.ndarray, n: int):
        start, end = np.asarray(start, dtype=np.float64), np.asarray(end, dtype=np.float64)
        self.curve = Curve(np.linspace(start, end, n), closed=False)
        self.h = float(np.linalg.norm(end - start)) / (n - 1)  # rest length of one edge
        K = self.curve.matrices.scalar_stiffness_matrix().tocsc()  # frozen at the straight line
        self.solve = splu(K[1:-1, 1:-1].tocsc()).solve  # Dirichlet ends
        # recovery uses the full H1 inner product (stiffness + weighted mass)
        mass = self.w_recover * self.h * identity(n - 2, format="csc")
        self.solve_recover = splu((K[1:-1, 1:-1] + mass).tocsc()).solve
        self.target, self.stuck = None, 0

    def update_obstacle_transform(self):
        self.obst_delta_rot = self.obstacle_geom.xmat.reshape(3, 3) @ self.obstacle_R0.T  # 𝑅^𝑇 = 𝑅^−1: Orthogonality
        self.obst_delta_trans = self.obstacle_geom.xpos - (self.obst_delta_rot @ self.obstacle_x0)

    def signed_distance(self, points: np.ndarray):
        """Signed distance (< 0 inside) and its gradient at world points (m, 3)."""
        _, dist, grad = wp_get_closest_points_to_mesh(
            np.ascontiguousarray((points - self.obst_delta_trans) @ self.obst_delta_rot, dtype=np.float32),
            self.obstacle_mesh, self.obstacle_mesh.device)
        return dist.reshape(-1).astype(np.float64), grad.reshape(-1, 3).astype(np.float64)  # @ self.obstacle_rot.T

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

    def _gaps(self, points: np.ndarray) -> np.ndarray:
        """Surface-to-surface gap per edge, finely sampled (< 0: overlap)."""
        with torch.no_grad():
            return self._segment_distances(torch.from_numpy(points), 4 * self.samples).numpy()

    def find_exit(self, directions=24) -> np.ndarray | None:
        """
        Shortest collision-free shape reached by moving the whole colliding span
        along one direction perpendicular to the chord, tapering to the pinned
        ends. Returns the target points, or None.
        """
        P = self.curve.points
        hit = np.flatnonzero(self._gaps(P) < 0)
        if len(hit) == 0:
            return None
        n = len(P)
        first, last = hit[0], hit[-1] + 1  # vertex span, including any clear part in between
        if first == 0 or last == n - 1:
            return None  # a pinned end is inside the obstacle: nothing can fix that
        i = np.arange(n)
        weight = np.minimum(1.0, np.minimum(i / first, (n - 1 - i) / (n - 1 - last)))

        chord = (P[-1] - P[0]) / np.linalg.norm(P[-1] - P[0])
        u = np.cross(chord, [0, 0, 1] if abs(chord[2]) < 0.9 else [0, 1, 0])
        u /= np.linalg.norm(u)
        v = np.cross(chord, u)
        angles = np.linspace(0, 2 * np.pi, directions, endpoint=False)
        dirs = np.cos(angles)[:, None] * u + np.sin(angles)[:, None] * v

        size = float(np.linalg.norm(np.ptp(self.obstacle_mesh.points.numpy(), axis=0)))
        for h in np.arange(1, int(2 * size / (0.5 * self.margin)) + 1) * 0.5 * self.margin:
            best, best_gap = None, 0.5 * self.margin
            for d in dirs:
                candidate = P + h * weight[:, None] * d
                gap = self._gaps(candidate).min()
                if gap >= best_gap:
                    best, best_gap = candidate, gap
            if best is not None:
                return best
        return None

    def _update_recovery(self) -> None:
        overlap = self._gaps(self.curve.points).min() < 0
        if not overlap:
            self.target, self.stuck = None, 0
        elif self.target is not None:
            if self._gaps(self.target).min() < 0:  # the obstacle moved onto the target
                self.target = self.find_exit()
        else:
            self.stuck += 1
            if self.stuck >= self.patience:
                self.target, self.stuck = self.find_exit(), 0

    def _objective(self, P: torch.Tensor) -> torch.Tensor:
        if self.target is None:
            return self._energy(P)
        # recovering: follow the target; the obstacle term is off, as it would fight this
        length = torch.linalg.norm(P[1:] - P[:-1], dim=1)
        stretch = self.w_stretch * ((length - self.h) ** 2).sum() / self.h
        bend = self.w_bend * ((P[2:] - 2 * P[1:-1] + P[:-2]) ** 2).sum() / self.h ** 3
        pull = 0.5 * self.w_recover * self.h * ((P - torch.from_numpy(self.target)) ** 2).sum()
        return stretch + bend + pull

    def iterate(self) -> bool:
        if self.recovery:
            self._update_recovery()
        recovering = self.target is not None
        P = torch.tensor(self.curve.points, requires_grad=True)
        E0 = self._objective(P)
        E0.backward()
        grad = P.grad.cpu().numpy()[1:-1]
        g = (self.solve_recover if recovering else self.solve)(grad)
        slope = float((grad * g).sum())
        self.value, self.grad_norm = E0.item(), np.sqrt(max(slope, 0.0))
        if self.grad_norm < 1e-6:
            # a flat spot that still overlaps must keep counting towards recovery
            return self.recovery and self._gaps(self.curve.points).min() < 0

        tau = min(2.0 * self.tau, 1.0)
        # never move a vertex more than half the tube radius + margin per iteration
        tau = min(tau, 0.5 * (self.tube + self.margin) / max(np.linalg.norm(g, axis=1).max(), 1e-12))
        for _ in range(30):
            trial = self.curve.points.copy()
            trial[1:-1] -= tau * g
            with torch.no_grad():
                E1 = self._objective(torch.from_numpy(trial)).item()
            if E1 <= self.value - 1e-4 * tau * slope:
                self.curve.points = trial
                self.value, self.tau = E1, tau
                return True
            tau *= 0.5
        return self.recovery and self._gaps(self.curve.points).min() < 0
