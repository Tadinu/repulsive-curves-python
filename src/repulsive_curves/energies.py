from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import numpy as np
import torch
import matplotlib.pyplot as plt


# ============================================================
# Pairwise kernels
# ============================================================
class Kernel(ABC):
    """
    Pairwise edge-edge kernel.

    Input:
      - P     : (n, 3) torch tensor of points
      - edges : (m, 2) torch.long tensor of edge endpoints
      - pairs : (K, 2) torch.long tensor of edge-pair indices

    Output:
      - values : (K,) torch tensor
    """

    def _pair_edges(
        self,
        P: torch.Tensor,
        edges: torch.Tensor,
        pairs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Gather endpoint coordinates for the requested edge pairs.

        Returns
        -------
        xi0, xi1, xj0, xj1 : each shape (K, 3)
        """
        if P.ndim != 2 or P.shape[1] != 3:
            raise ValueError(f"Kernel._pair_edges(): expected P to have shape (n, 3), got {tuple(P.shape)}.")
        if edges.ndim != 2 or edges.shape[1] != 2:
            raise ValueError(f"Kernel._pair_edges(): expected edges to have shape (m, 2), got {tuple(edges.shape)}.")
        if pairs.ndim != 2 or pairs.shape[1] != 2:
            raise ValueError(f"Kernel._pair_edges(): expected pairs to have shape (K, 2), got {tuple(pairs.shape)}.")

        I = pairs[:, 0]
        J = pairs[:, 1]

        i0 = edges[I, 0]
        i1 = edges[I, 1]
        j0 = edges[J, 0]
        j1 = edges[J, 1]

        return P[i0], P[i1], P[j0], P[j1]

    @abstractmethod
    def pair_values(
        self,
        P: torch.Tensor,
        edges: torch.Tensor,
        pairs: torch.Tensor,
    ) -> torch.Tensor:
        """
        Evaluate the kernel on the requested edge pairs.

        Returns
        -------
        values : (K,) torch.Tensor
        """
        ...


@dataclass(frozen=True)
class CoulombKernel(Kernel):
    alpha: float = 2.0
    eps: float = 1e-12

    def pair_values(
        self,
        P: torch.Tensor,
        edges: torch.Tensor,
        pairs: torch.Tensor,
    ) -> torch.Tensor:
        xi0, xi1, xj0, xj1 = self._pair_edges(P, edges, pairs)

        d00 = torch.linalg.norm(xi0 - xj0, dim=-1).clamp_min(self.eps).pow(-self.alpha)
        d01 = torch.linalg.norm(xi0 - xj1, dim=-1).clamp_min(self.eps).pow(-self.alpha)
        d10 = torch.linalg.norm(xi1 - xj0, dim=-1).clamp_min(self.eps).pow(-self.alpha)
        d11 = torch.linalg.norm(xi1 - xj1, dim=-1).clamp_min(self.eps).pow(-self.alpha)

        return 0.25 * (d00 + d01 + d10 + d11)


@dataclass(frozen=True)
class TangentPointKernel(Kernel):
    alpha: float = 2.0
    beta: float = 4.5
    eps: float = 1e-12

    def pair_values(
        self,
        P: torch.Tensor,
        edges: torch.Tensor,
        pairs: torch.Tensor,
    ) -> torch.Tensor:
        xi0, xi1, xj0, xj1 = self._pair_edges(P, edges, pairs)

        T = xi1 - xi0
        T = T / torch.linalg.norm(T, dim=-1, keepdim=True).clamp_min(self.eps)

        d00 = xi0 - xj0
        d01 = xi0 - xj1
        d10 = xi1 - xj0
        d11 = xi1 - xj1

        def phi(d: torch.Tensor) -> torch.Tensor:
            num = torch.linalg.norm(torch.cross(T, d, dim=-1), dim=-1).pow(self.alpha)
            den = torch.linalg.norm(d, dim=-1).clamp_min(self.eps).pow(self.beta)
            return num / den

        return 0.25 * (phi(d00) + phi(d01) + phi(d10) + phi(d11))



# ============================================================
# Energy functional and gradient computation
# ============================================================
@dataclass
class Energy:
    kernel: Kernel
    device: torch.device | str = "cpu"

    _edges_torch: torch.Tensor | None = None
    _pairs_torch: torch.Tensor | None = None
    _cached_connectivity_id: int | None = None
    _cached_device: str | None = None

    def _ensure_torch_connectivity(self, curve) -> None:
        conn_id = id(curve.connectivity)
        dev = str(self.device)

        if conn_id != self._cached_connectivity_id or dev != self._cached_device:
            self._edges_torch = torch.as_tensor(
                curve.connectivity.edges.copy(),
                device=self.device,
                dtype=torch.long,
            )
            self._pairs_torch = torch.as_tensor(
                curve.connectivity.nonadj_edge_pairs.copy(),
                device=self.device,
                dtype=torch.long,
            )
            self._cached_connectivity_id = conn_id
            self._cached_device = dev

    def _edge_lengths_torch(
        self,
        P: torch.Tensor,
        edges: torch.Tensor,
    ) -> torch.Tensor:
        e = P[edges[:, 1]] - P[edges[:, 0]]
        return torch.linalg.norm(e, dim=-1)

    def _energy_torch(self, P: torch.Tensor, curve) -> torch.Tensor:
        self._ensure_torch_connectivity(curve)

        edges = self._edges_torch
        pairs = self._pairs_torch

        I = pairs[:, 0]
        J = pairs[:, 1]

        L = self._edge_lengths_torch(P, edges)
        Kvals = self.kernel.pair_values(P, edges, pairs)

        return torch.sum(Kvals * L[I] * L[J])

    def value(self, curve) -> float:
        P = torch.as_tensor(curve.points, device=self.device, dtype=torch.float64)

        with torch.no_grad():
            E = self._energy_torch(P, curve)

        return float(E.item())

    def grad(self, curve) -> np.ndarray:
        _, g = self.value_and_grad(curve)
        return g

    def value_and_grad(self, curve) -> tuple[float, np.ndarray]:
        P = torch.as_tensor(
            curve.points,
            device=self.device,
            dtype=torch.float64,
        ).detach().clone()
        P.requires_grad_(True)

        E = self._energy_torch(P, curve)
        E.backward()

        return float(E.item()), P.grad.detach().cpu().numpy()

    def grad_check(self, curve, perturbation) -> None:
        num_samples = 50
        h_grid = np.logspace(-8, 2, num_samples, endpoint=True)
        absolute_errors = []

        pts = curve.points
        per_pts = perturbation.points

        analytical_dir_deriv = np.vdot(self.grad(curve), per_pts)

        E0 = self.value(curve)

        for h in h_grid:
            trial = curve.copy()
            trial.points = pts + h * per_pts
            numerical_dir_deriv = (self.value(trial) - E0) / h
            absolute_errors.append(np.abs(analytical_dir_deriv - numerical_dir_deriv))

        plt.figure(figsize=(6, 4))
        plt.loglog(h_grid, h_grid, linestyle="--", label="O(h)")
        plt.loglog(h_grid, absolute_errors, label="error")
        plt.xlabel("Step size $h$")
        plt.ylabel("Forward difference error")
        plt.title("Directional derivative check")
        plt.grid(True, which="both", ls="--", linewidth=0.7)
        plt.legend()
        plt.show()