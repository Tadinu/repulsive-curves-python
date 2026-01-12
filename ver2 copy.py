from __future__ import annotations
from dataclasses import dataclass
from abc import ABC, abstractmethod
import numpy as np
import scipy # (not used currently, but may be useful for future enhancements)
import sys
import torch
import matplotlib.pyplot as plt
import plotly.graph_objects as go

# Set numpy to use double precision
np.set_printoptions(precision=15)




# ====================================================
# Representation of a discrete curve 
# ====================================================
@dataclass
class Curve:
    """
    Representation of a curve by ordered vertices (polygonal chain).

    Geometry (vertex coordinates) may change over time, but topology (vertex ordering, closed/open)
    is fixed. The number of vertices N is also fixed.
    """
    points: np.ndarray          # shape (N, dim); ordered vertices (where dim is the ambient dimension)
    closed: bool = True         # whether last vertex connects to first

    def __init__(self, points: np.ndarray, closed: bool = True):
        """
        Parameters
        ----------
        points : np.ndarray, shape (N, d)
            Vertex coordinates (should have dtype float64). Stored *by reference* for memory reasons.
            Each position (row) in the array should be distinct. Curve is formed by connecting points in order.
            An open curve should have at least 2 vertices; a closed curve at least 3. Finally, dim should be at least 2.
            
        closed : bool, optional
            Whether the curve is closed.
        """
        self.points = points
        self.closed = bool(closed)

    def copy(self) -> "Curve":
        """Return a deep copy of the curve."""
        return Curve(self.points.copy(), self.closed)

    @property
    def N(self) -> int:
        """Number of vertices."""
        return self.points.shape[0]

    @property
    def dim(self) -> int:
        """Ambient dimension (2 or 3 typically)."""
        return self.points.shape[1]

    def edges(self) -> np.ndarray:
        """
        Return the edge list of the curve.

        Returns
        -------
        edges : np.ndarray, shape (M, 2)
            Each row (i, j) represents an edge connecting vertex i to vertex j (where i and j are row indices in self.points).
            - If closed=True: M = N, edges are (0,1), (1,2), ..., (N-1,0)
            - If closed=False: M = N-1, edges are (0,1), ..., (N-2,N-1)

        Notes
        -----
        This method encodes connectivity only.
        """
        N = self.N
        if self.closed:
            idx = np.arange(N)
            return np.column_stack((idx, (idx + 1) % N))
        else:
            idx = np.arange(N - 1)
            return np.column_stack((idx, idx + 1))
    
    def nonadjacent_edges(self, edges: np.ndarray) -> np.ndarray:
        """
        Return all ordered pairs (I, J) of non-adjacent edges.

        Parameters
        ----------
        edges : np.ndarray, shape (M, 2)
            Edge list corresponding to this Curve. Passed by reference for efficiency (to reduce the number of calls to self.edges()).

        Returns
        -------
        pairs : np.ndarray, shape (P, 2)
            Each row (I, J) represents a non-adjacent ordered pair of edges.
            I, J are row indices in the Curve's edge list. 
        
        Notes
        -----
        Two edges are considered adjacent if they share at least one vertex.
        Because all ordered pairs are returned, if (I, J) is a row in the output, then (J, I) is also a row in the output.
        """
        # edges (M,2)
        e0 = edges[:, 0]
        e1 = edges[:, 1]

        # (M, M) adjacency matrix between edges: share any endpoint
        adj = (
            (e0[:, None] == e0[None, :]) |
            (e0[:, None] == e1[None, :]) |
            (e1[:, None] == e0[None, :]) |
            (e1[:, None] == e1[None, :])
        )

        I_all, J_all = np.where(~adj)
        pairs = np.column_stack((I_all, J_all))

        return pairs  # (P,2)




# ============================================================================
# Vectorized kernels (PyTorch implementation for interfacing with autograd)
# ============================================================================
class Kernel(ABC):
    """Vectorized edge-edge kernel. Returns kernel matrix K(P, edges) of shape (M, M), 
    where P is an (N, dim) torch.Tensor of N dim-dimensional vertices, 'edges' is the corresponding edge list of shape (M, 2),
    and M is the number of edges. Each row of 'edges' specifies the endpoints of an edge as row indices (vertices) of P.
    """

    @abstractmethod
    def K(self, P: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
        ...

@dataclass(frozen=True)
class CoulombKernel(Kernel):
    alpha: float = 2.0
    eps: float = 1e-3

    def K(self, P: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
        e0 = edges[:, 0]
        e1 = edges[:, 1]

        diff_e0_e0 = P[e0, None, :] - P[None, e0, :]
        diff_e0_e1 = P[e0, None, :] - P[None, e1, :]
        diff_e1_e0 = P[e1, None, :] - P[None, e0, :]
        diff_e1_e1 = P[e1, None, :] - P[None, e1, :]
        K_e0_e0 = torch.linalg.norm(diff_e0_e0, dim=-1).clamp_min(self.eps).pow(-self.alpha)
        K_e0_e1 = torch.linalg.norm(diff_e0_e1, dim=-1).clamp_min(self.eps).pow(-self.alpha)
        K_e1_e0 = torch.linalg.norm(diff_e1_e0, dim=-1).clamp_min(self.eps).pow(-self.alpha)
        K_e1_e1 = torch.linalg.norm(diff_e1_e1, dim=-1).clamp_min(self.eps).pow(-self.alpha)

        K = 0.25 * (K_e0_e0 + K_e0_e1 + K_e1_e0 + K_e1_e1) # (M,M)
        return K

@dataclass(frozen=True)
class TangentPointKernel(Kernel):
    alpha: float = 2.0
    beta: float = 4.5
    eps : float = 1e-3

    def K(self, P: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
        e0 = edges[:, 0]
        e1 = edges[:, 1]

        diff_e0_e0 = P[e0, None, :] - P[None, e0, :]
        diff_e0_e1 = P[e0, None, :] - P[None, e1, :]
        diff_e1_e0 = P[e1, None, :] - P[None, e0, :]
        diff_e1_e1 = P[e1, None, :] - P[None, e1, :]

        # tangent vectors
        T = P[e1] - P[e0]  # (M, dim)  
        T = T / torch.linalg.norm(T, dim=-1, keepdim=True).clamp_min(self.eps)  # (M, dim)  

        num_e0_e0 = torch.linalg.norm(torch.linalg.cross(T[:, None, :], diff_e0_e0, dim=-1), dim=-1).pow(self.alpha)
        num_e0_e1 = torch.linalg.norm(torch.linalg.cross(T[:, None, :], diff_e0_e1, dim=-1), dim=-1).pow(self.alpha)
        num_e1_e0 = torch.linalg.norm(torch.linalg.cross(T[:, None, :], diff_e1_e0, dim=-1), dim=-1).pow(self.alpha)
        num_e1_e1 = torch.linalg.norm(torch.linalg.cross(T[:, None, :], diff_e1_e1, dim=-1), dim=-1).pow(self.alpha) # clamp max?

        denom_e0_e0 = torch.linalg.norm(diff_e0_e0, dim=-1).clamp_min(self.eps).pow(self.beta)
        denom_e0_e1 = torch.linalg.norm(diff_e0_e1, dim=-1).clamp_min(self.eps).pow(self.beta)
        denom_e1_e0 = torch.linalg.norm(diff_e1_e0, dim=-1).clamp_min(self.eps).pow(self.beta)
        denom_e1_e1 = torch.linalg.norm(diff_e1_e1, dim=-1).clamp_min(self.eps).pow(self.beta)

        K_e0_e0 = num_e0_e0 / denom_e0_e0
        K_e0_e1 = num_e0_e1 / denom_e0_e1
        K_e1_e0 = num_e1_e0 / denom_e1_e0
        K_e1_e1 = num_e1_e1 / denom_e1_e1

        K = 0.25 * (K_e0_e0 + K_e0_e1 + K_e1_e0 + K_e1_e1) # (M,M)
        return K
    
@dataclass(frozen=True)
class Energy:
    kernel: Kernel
    device: str

    def _energy_torch(self, P: torch.Tensor, edges: torch.Tensor, nonadjacent_edges: torch.Tensor) -> torch.Tensor:
        """
        P: (N,dim) on self.device
        returns: scalar torch tensor
        """

        e0 = edges[:, 0]
        e1 = edges[:, 1]
        I = nonadjacent_edges[:, 0]
        J = nonadjacent_edges[:, 1]

        # edge lengths L (M,)
        seg = P[e1] - P[e0]
        L = torch.linalg.norm(seg, dim=-1)

        # K (M,M)
        K = self.kernel.K(P, edges)

        W_IJ = L[I] * L[J] # (P,)

        return torch.sum(K[I, J] * W_IJ)

    def value(self, curve: "Curve") -> float:
        edges_np = curve.edges()
        nonadj_edges_np = curve.nonadjacent_edges(edges_np)
        
        P = torch.as_tensor(curve.points, device=self.device)
        edges = torch.as_tensor(edges_np, device=self.device, dtype=torch.long)
        nonadjacent_edges = torch.as_tensor(nonadj_edges_np, device=self.device, dtype=torch.long)

        with torch.no_grad():
            E = self._energy_torch(P, edges, nonadjacent_edges)
        return E.item()

    def grad(self, curve: "Curve") -> np.ndarray:
        _, g = self.value_and_grad(curve)
        return g

    # Optional convenience (often faster than calling value() then grad())
    def value_and_grad(self, curve: "Curve") -> tuple[float, np.ndarray]:
        edges_np = curve.edges()
        nonadj_edges_np = curve.nonadjacent_edges(edges_np)

        P = torch.as_tensor(curve.points, device=self.device).detach().clone()
        edges = torch.as_tensor(edges_np, device=self.device, dtype=torch.long)
        nonadjacent_edges = torch.as_tensor(nonadj_edges_np, device=self.device, dtype=torch.long)

        P.requires_grad_(True)
        E = self._energy_torch(P, edges, nonadjacent_edges)
        E.backward()
        return E.item(), P.grad.detach().cpu().numpy()
    
    def grad_check(self, curve: Curve, perturbation: Curve):
        """Numerical gradient check for debugging."""
        num_samples = 50
        h_grid = np.logspace(-8, 2, num_samples, endpoint=True)
        absolute_errors = []
        pts = curve.points
        per_pts = perturbation.points

        analytical_dir_deriv = np.vdot(self.grad(curve), per_pts)

        for (i, h) in enumerate(h_grid):
            numerical_dir_deriv = (self.value(Curve(pts + h * per_pts, curve.closed)) - self.value(curve)) / h
            absolute_errors.append(np.abs(analytical_dir_deriv - numerical_dir_deriv))
        
        # Plot: log-log scale
        plt.figure(figsize=(6,4))
        plt.loglog(h_grid, h_grid, color="red", linestyle="--", label="O(h)")
        plt.loglog(h_grid, absolute_errors, color="blue")
        plt.xlabel("Step size $h$")
        plt.ylabel("Forward difference error")
        plt.title("Error in directional derivative approximation")
        plt.grid(True, which="both", ls="--", linewidth=0.7)
        plt.show()





# ================================================
# Inner products (determine descent directions)
# ================================================
class InnerProduct(ABC):
    @abstractmethod
    def descent_direction(self, curve: Curve, grad: np.ndarray) -> np.ndarray:
        # Given a polygonal curve and the L2 gradient (w.r.t vertex coordinates) of an energy 
        # functional at that curve, return the descent direction according to this inner product
        ...

class L2InnerProduct(InnerProduct):
    def descent_direction(self, curve: Curve, grad: np.ndarray) -> np.ndarray:
        return grad
    
# look up if there are inner product classes already present in numpy (and we can inherit from them)



class Integrator(ABC):
    @abstractmethod
    def step(self, curve: Curve, direction: np.ndarray) -> Curve:
        ...

# @dataclass
# class ExplicitEuler:
#     step_size: float = 1e-2
#     def step(self, curve: Curve, direction: np.ndarray) -> Curve:
#         new_pts = curve.points - self.step_size * direction
#         return Curve(new_pts, closed=curve.closed)
    





def resample_by_arclength(points: np.ndarray,
                          N: int,
                          closed: bool,
                          keep_ends: bool = True,
                          eps: float = 1e-12) -> np.ndarray:
    P = np.asarray(points, dtype=np.float64)
    # wrap for closed
    Pw = np.vstack([P, P[0]]) if closed else P
    seg = Pw[1:] - Pw[:-1]
    L = np.linalg.norm(seg, axis=1)
    good = L > eps
    if not np.all(good):
        keep_idx = np.r_[True, good]
        Pw = Pw[keep_idx]
        seg = Pw[1:] - Pw[:-1]
        L = np.linalg.norm(seg, axis=1)
        if L.size == 0:
            return P.copy()

    s = np.concatenate([[0.0], np.cumsum(L)])
    total = s[-1]
    if total <= eps:
        return P.copy()

    if closed:
        targets = np.linspace(0.0, total, N+1)[:-1]
    else:
        targets = np.linspace(0.0, total, N)

    idx = np.searchsorted(s, targets, side='right') - 1
    idx = np.clip(idx, 0, len(L)-1)
    u = (targets - s[idx]) / L[idx]
    Q = Pw[idx] + seg[idx] * u[:, None]
    if not closed and keep_ends and N >= 2:
        Q[0]  = Pw[0]
        Q[-1] = Pw[-1]
    return Q





@dataclass
class ExplicitEuler:
    step_size: float = 1e-5
    keep_endpoints: bool = True  # only relevant for open curves

    def step(self, curve: Curve, direction: np.ndarray) -> Curve:
        # Euler update
        new_pts = curve.points - self.step_size * direction
        # Resample every step, keep same N
        new_pts = resample_by_arclength(
            new_pts,
            N=curve.N,
            closed=curve.closed,
            keep_ends=(self.keep_endpoints and not curve.closed)
        )
        return Curve(new_pts, closed=curve.closed)




# ---------- helpers ----------
def total_length(points: np.ndarray, closed: bool) -> float:
    N = points.shape[0]
    e0 = np.arange(N if closed else N-1)
    e1 = (e0 + 1) % N if closed else (e0 + 1)
    seg = points[e1] - points[e0]
    return np.linalg.norm(seg, axis=1).sum()

def project_length_uniform(points: np.ndarray, closed: bool, L0: float, anchor="centroid"):
    L = total_length(points, closed)
    if L <= 0: 
        return points
    s = L0 / L
    if anchor == "centroid":
        c = points.mean(axis=0, keepdims=True)
    elif anchor == "first":
        c = points[0:1]
    elif anchor == "last":
        c = points[-1:]
    else:
        c = points.mean(axis=0, keepdims=True)
    return c + s * (points - c)


@dataclass
class ProjectedEuler(ExplicitEuler):
    L0: float | None = None
    anchor: str = "centroid"          # 'centroid' | 'first' | 'last'
    fix_endpoints: bool = False       # for open curves

    def step(self, curve: Curve, direction: np.ndarray) -> Curve:
        new_pts = curve.points - self.step_size * direction

        # optional: keep endpoints fixed on open curves
        if self.fix_endpoints and not curve.closed:
            new_pts[0]  = curve.points[0]
            new_pts[-1] = curve.points[-1]

        # length projection
        if self.L0 is not None:
            new_pts = project_length_uniform(new_pts, curve.closed, self.L0, self.anchor)

            # if you fixed endpoints, re-impose them after scaling
            if self.fix_endpoints and not curve.closed:
                new_pts[0]  = curve.points[0]
                new_pts[-1] = curve.points[-1]

                
        new_pts = resample_by_arclength(
            new_pts,
            N=curve.N,
            closed=curve.closed,
            keep_ends=(self.keep_endpoints and not curve.closed)
        )
        return Curve(new_pts, closed=curve.closed)



# ===========
# Simulation
# ===========
@dataclass
class GradientFlow:
    energy: Energy
    inner_product: InnerProduct
    integrator: Integrator
    LBFGS: bool = False      # whether to use L-BFGS (else gradient descent)
    T: int = 100
    verbose: bool = True
    cfg: dict | None = None   # config dict for LBFGS parameters

    def generate_traj(self, curve0: Curve) -> np.ndarray:
        traj = np.empty((self.T + 1, curve0.N, curve0.dim), dtype=curve0.points.dtype)
        curve = curve0.copy()
        traj[0] = curve.points

        if self.LBFGS:
            device = self.energy.device

            # Topology is fixed; precompute once
            edges_np = curve.edges()
            nonadj_np = curve.nonadjacent_edges(edges_np)

            edges = torch.as_tensor(edges_np, device=device, dtype=torch.long)
            nonadj = torch.as_tensor(nonadj_np, device=device, dtype=torch.long)

            # Parameter we optimize
            P = torch.as_tensor(curve.points, device=device, dtype=torch.float64).clone().detach()
            P.requires_grad_(True)

            optimizer = torch.optim.LBFGS(
                [P],
                lr=self.cfg["lr"],
                max_iter=self.cfg["max_iter"],
                history_size=self.cfg["history_size"],
                line_search_fn=self.cfg["line_search_fn"],
            )

            def closure():
                optimizer.zero_grad(set_to_none=True)
                E = self.energy._energy_torch(P, edges, nonadj)
                E.backward()
                return E


            # pull optional constraint/resample settings from the integrator (ProjectedEuler)
            L0 = getattr(self.integrator, "L0", None)
            anchor = getattr(self.integrator, "anchor", "centroid")
            keep_endpoints = getattr(self.integrator, "keep_endpoints", True)
            fix_endpoints = getattr(self.integrator, "fix_endpoints", False)

            if fix_endpoints and (not curve.closed):
                end0 = curve0.points[0].copy()
                end1 = curve0.points[-1].copy()


            for t in range(1, self.T + 1):
                E = optimizer.step(closure)  # LBFGS update (may call closure multiple times)

                # ---- post-step: project + resample ----

                # 1) sync torch and numpy (cpu view if device=="cpu")
                curve.points[...] = P.detach().cpu().numpy()

                # 2) optionally re-impose fixed endpoints (open curves)
                if fix_endpoints and (not curve.closed):
                    curve.points[0] = end0
                    curve.points[-1] = end1

                # 3) length projection about anchor (in-place)
                if L0 is not None:
                    L = total_length(curve.points, curve.closed)
                    if L > 0.0:
                        s = L0 / L
                        if anchor == "centroid":
                            c = curve.points.mean(axis=0, keepdims=True)
                        elif anchor == "first":
                            c = curve.points[0:1]
                        elif anchor == "last":
                            c = curve.points[-1:]
                        else:
                            c = curve.points.mean(axis=0, keepdims=True)
                        curve.points[...] = c + s * (curve.points - c)

                        # if fixed endpoints, scaling moved them—re-pin them
                        if fix_endpoints and (not curve.closed):
                            curve.points[0] = end0
                            curve.points[-1] = end1

                # 4) resample (writes a new array; copy back into existing curve.points)
                curve.points[...] = resample_by_arclength(
                    curve.points,
                    N=curve.N,
                    closed=curve.closed,
                    keep_ends=(keep_endpoints and not curve.closed),
                )

                # 5) if fixed endpoints, re-pin again (just to be safe)
                if fix_endpoints and (not curve.closed):
                    curve.points[0] = end0
                    curve.points[-1] = end1

                # 6) sync numpy -> torch parameter (in-place, no autograd)
                with torch.no_grad():
                    if device == "cpu":
                        P.copy_(torch.from_numpy(curve.points))  # cheap wrapper, then copy_
                    else:
                        P.copy_(torch.as_tensor(curve.points, device=device, dtype=P.dtype))

                traj[t] = curve.points
                if self.verbose:
                    print(f"Iteration {t}/{self.T} complete — E = {float(E):.6e}")

            return traj
        
        # else: explicit Euler gradient descent
        for t in range(1, self.T + 1):
            grad = self.energy.grad(curve)
            direction = self.inner_product.descent_direction(curve, grad)
            curve = self.integrator.step(curve, direction)
            traj[t] = curve.points
            if self.verbose:
                val = self.energy.value(curve)
                print(f"Iteration {t}/{self.T} complete — E = {val:.6e}")
        return traj





# -------------
# Test shapes
# -------------
def arc_points(N=200):
    t = np.linspace(0, 3*np.pi/2, N, endpoint=False)
    x = np.cos(t); y = np.sin(t); z = np.zeros_like(t)
    return np.stack([x, y, z], axis=1)

def trefoil_points(N=200):
    t = np.linspace(0, 2*np.pi, N, endpoint=False)
    x = (2 + np.cos(3*t)) * np.cos(2*t)
    y = (2 + np.cos(3*t)) * np.sin(2*t)
    z = np.sin(3*t)
    return np.stack([x, y, z], axis=1)

def torus_points(N=200, R=-0.5, r=-1.1, p=5, q=-1.2):
    t = np.linspace(0, 2*np.pi, N, endpoint=False)
    x = (R + r*np.cos(q*t)) * np.cos(p*t)
    y = (R + r*np.cos(q*t)) * np.sin(p*t)
    z = r*np.sin(q*t)
    return np.stack([x, y, z], axis=1)

def lissajous_points(N=200, n1=-5, n2=-4.3, n3=0.9, phi1=3.05, phi2=-1, phi3=3.1):
    t = np.linspace(0, 2*np.pi, N, endpoint=False)
    x = np.cos(n1*t+phi1)
    y = np.cos(n2*t+phi2)
    z = np.cos(n3*t+phi3)
    return np.stack([x, y, z], axis=1)

# ---------------
# Plot (unchanged)
# ---------------
def visualize_trajectory(
    traj,
    closed=True,
    show_vertices=False,
    vertex_size=4,
    vertex_color="rgb(30,144,255)",
    line_width=5,
    line_color="blue",
    frame_ms=100,
    fps=None,
    pad_fraction=0.05,
):
    if fps is not None and fps > 0:
        frame_ms = int(1000 / fps)
    P, N, _ = traj.shape

    xyz_min = traj.min(axis=(0, 1))
    xyz_max = traj.max(axis=(0, 1))
    span = xyz_max - xyz_min
    R = 0.5 * float(span.max()) or 1.0
    center = (xyz_min + xyz_max) / 2.0
    R *= (1.0 + pad_fraction)
    rx = [float(center[0] - R), float(center[0] + R)]
    ry = [float(center[1] - R), float(center[1] + R)]
    rz = [float(center[2] - R), float(center[2] + R)]

    def close_curve(curve):
        return np.vstack([curve, curve[0]]) if closed else curve

    frames = []
    for t in range(P):
        curve = close_curve(traj[t])
        traces = [go.Scatter3d(
            x=curve[:,0], y=curve[:,1], z=curve[:,2],
            mode="lines", line=dict(color=line_color, width=line_width),
            showlegend=False)]
        if show_vertices:
            verts = traj[t] if closed else curve
            traces.append(go.Scatter3d(
                x=verts[:,0], y=verts[:,1], z=verts[:,2],
                mode="markers", marker=dict(size=vertex_size, color=vertex_color),
                showlegend=False))
        frames.append(go.Frame(data=traces, name=str(t)))

    curve0 = close_curve(traj[0])
    init_traces = [go.Scatter3d(
        x=curve0[:,0], y=curve0[:,1], z=curve0[:,2],
        mode="lines", line=dict(color=line_color, width=line_width),
        showlegend=False)]
    if show_vertices:
        verts0 = traj[0] if closed else curve0
        init_traces.append(go.Scatter3d(
            x=verts0[:,0], y=verts0[:,1], z=verts0[:,2],
            mode="markers", marker=dict(size=vertex_size, color=vertex_color),
            showlegend=False))

    fig = go.Figure(
        data=init_traces,
        layout=go.Layout(
            scene=dict(xaxis=dict(range=rx, autorange=False),
                       yaxis=dict(range=ry, autorange=False),
                       zaxis=dict(range=rz, autorange=False),
                       aspectmode="cube"),
            updatemenus=[dict(
                type="buttons",
                buttons=[
                    dict(label="Play", method="animate",
                         args=[None, dict(frame=dict(duration=frame_ms, redraw=True),
                                          fromcurrent=True, mode="immediate")]),
                    dict(label="Pause", method="animate",
                         args=[[None], dict(frame=dict(duration=0, redraw=False),
                                            mode="immediate")]),
                ]
            )]
        ),
        frames=frames
    )
    fig.update_layout(
        sliders=[{
            "steps": [{"args": [[str(t)], {"frame": {"duration": 0, "redraw": True},
                                           "mode": "immediate"}],
                       "label": str(t), "method": "animate"} for t in range(P)],
            "currentvalue": {"prefix": "Iteration: "}
        }]
    )
    fig.show()



from pathlib import Path

def save_traj(traj, base="traj", compressed=True):
    """
    Save traj to a unique filename.
    Returns the full filepath used.
    - If compressed=True: writes .npz (smaller on disk)
    - Else: writes .npy (fastest)
    """
    ext = ".npz" if compressed else ".npy"
    stem = Path(base).with_suffix("").name
    parent = Path(base).parent
    parent.mkdir(parents=True, exist_ok=True)

    # pick a unique path: stem.ext, stem_001.ext, stem_002.ext, ...
    cand = parent / f"{stem}{ext}"
    k = 1
    while cand.exists():
        cand = parent / f"{stem}_{k:03d}{ext}"
        k += 1

    if compressed:
        np.savez_compressed(cand, points=traj)
    else:
        np.save(cand, traj)
    return str(cand)

def load_traj(path):
    """
    Load traj saved by save_traj(...).
    Works for both .npz (compressed) and .npy.
    """
    path = Path(path)
    if path.suffix == ".npz":
        return np.load(path)["points"]
    else:  # ".npy"
        return np.load(path)

def sample_every_kth_frame(traj, k, include_last=False):
    """
    Return a downsampled trajectory keeping frames 0, k, 2k, ...
    
    Parameters
    ----------
    traj : array-like, shape (P, N, d)
        Full trajectory.
    k : int
        Keep every k-th frame (k >= 1).
    include_last : bool, default False
        If True and the last frame isn't already included by the stride,
        append it to the result.

    Returns
    -------
    traj_sub : ndarray
        Downsampled trajectory.
    """
    traj = np.asarray(traj)
    if k <= 0:
        raise ValueError("k must be a positive integer")
    sub = traj[::k]
    if include_last and (sub.shape[0] == 0 or not np.shares_memory(sub[-1], traj[-1])):
        # append the final frame if not already included
        sub = np.concatenate([sub, traj[-1:]], axis=0)
    return sub

# ------------
# Example run
# ------------
if __name__ == "__main__":

    traj = np.load("freedman-he-wang-600.npz")["points"]
    curve0 = Curve(traj, closed=True)
    pts = curve0.points
    total_length0 = total_length(pts, closed=True)
    print(11.6494947708 * np.power(total_length0 / (2 * np.pi), -0.5))
    # edges = curve0.edges()
    # seg = curve0.points[edges[:,1]] - curve0.points[edges[:,0]]
    # h = np.mean(np.linalg.norm(seg, axis=1))

    # param_sweep = [
    #      # ----- Very stable / barrier is gentle -----
    #      dict(name="S01", alpha=1.0, eps_factor=0.05, lr=0.2, max_iter=1, history_size=10, line_search_fn="strong_wolfe"),
    #      dict(name="S02", alpha=1.0, eps_factor=0.03, lr=0.3, max_iter=1, history_size=10, line_search_fn="strong_wolfe"),
    #      dict(name="S03", alpha=1.5, eps_factor=0.05, lr=0.2, max_iter=1, history_size=10, line_search_fn="strong_wolfe"),
    #      dict(name="S04", alpha=1.5, eps_factor=0.03, lr=0.3, max_iter=1, history_size=10, line_search_fn="strong_wolfe"),
    #      dict(name="S05", alpha=1.0, eps_factor=0.02, lr=0.3, max_iter=1, history_size=10, line_search_fn="strong_wolfe"),
    #      dict(name="S06", alpha=1.5, eps_factor=0.02, lr=0.3, max_iter=1, history_size=10, line_search_fn="strong_wolfe"),

    #      # ----- Balanced: stronger barrier, still usually stable -----
    #      dict(name="S07", alpha=1.5, eps_factor=0.02, lr=0.5, max_iter=1, history_size=10, line_search_fn="strong_wolfe"),
    #      dict(name="S08", alpha=2.0, eps_factor=0.03, lr=0.3, max_iter=1, history_size=10, line_search_fn="strong_wolfe"),
    #      dict(name="S09", alpha=2.0, eps_factor=0.02, lr=0.3, max_iter=1, history_size=10, line_search_fn="strong_wolfe"),
    #      dict(name="S10", alpha=2.0, eps_factor=0.02, lr=0.5, max_iter=1, history_size=10, line_search_fn="strong_wolfe"),
    #      dict(name="S11", alpha=1.5, eps_factor=0.015, lr=0.3, max_iter=1, history_size=20, line_search_fn="strong_wolfe"),
    #      dict(name="S12", alpha=2.0, eps_factor=0.015, lr=0.3, max_iter=1, history_size=20, line_search_fn="strong_wolfe"),

    #      # ----- Faster per outer-step (riskier): allow a few inner iters -----
    #      # Use these only if max_iter=1 configs are stable but too slow.
    #      dict(name="S13", alpha=1.5, eps_factor=0.02, lr=0.3, max_iter=3, history_size=10, line_search_fn="strong_wolfe"),
    #      dict(name="S14", alpha=2.0, eps_factor=0.02, lr=0.3, max_iter=3, history_size=10, line_search_fn="strong_wolfe"),
    #      dict(name="S15", alpha=2.0, eps_factor=0.015, lr=0.2, max_iter=5, history_size=10, line_search_fn="strong_wolfe"),

    #      # ----- Stiff barrier (more “no crossing”, but can get jumpy) -----
    #      dict(name="S16", alpha=2.0, eps_factor=0.01, lr=0.2, max_iter=1, history_size=20, line_search_fn="strong_wolfe"),
    #      dict(name="S17", alpha=2.0, eps_factor=0.01, lr=0.3, max_iter=1, history_size=20, line_search_fn="strong_wolfe"),
    #      dict(name="S18", alpha=2.5, eps_factor=0.015, lr=0.2, max_iter=1, history_size=20, line_search_fn="strong_wolfe"),
    #      dict(name="S19", alpha=2.5, eps_factor=0.01, lr=0.2, max_iter=1, history_size=20, line_search_fn="strong_wolfe"),

    #      # ----- No line search (only if you *must*): lr must be tiny -----
    #      dict(name="S20", alpha=1.5, eps_factor=0.02, lr=1e-3, max_iter=1, history_size=10, line_search_fn=None),
    #  ]


    # cfg = param_sweep[0] # choose one configuration here
    # # kernel = CoulombKernel(alpha=cfg["alpha"], eps = cfg["eps_factor"] * h)




    # kernel = TangentPointKernel(alpha=2.0, beta=4.5, eps=0.000001)
    # energy = Energy(kernel=kernel, device="cuda")
    # inner = L2InnerProduct()
    # stepper = ProjectedEuler(step_size=2.05e-5, L0=total_length(curve0.points, curve0.closed), anchor="centroid", fix_endpoints=False)
    # sim = GradientFlow(energy, inner, stepper, LBFGS=False, T=50000, verbose=True, cfg=cfg)

    # #energy.grad_check(curve0, perturbation=Curve(np.random.randn(*curve0.points.shape)*1e-6, closed=True))
    # traj = sim.generate_traj(curve0)
    # #traj = load_traj("outputs/freedman_traj_600_coulomb_FIRSTTEST.npz")
    # #fname = save_traj(traj, base="outputs/freedman_traj_600_coulomb_FIRSTTEST", compressed=True)
    # light_traj = sample_every_kth_frame(traj, k=10, include_last=True)
    # visualize_trajectory(light_traj, closed=True, show_vertices=True, fps=23)

    # # N = 50
    # # pts = trefoil_points(N)
    # # curve0 = Curve(pts, closed=False)

    # # kernel = CoulombKernel(alpha=2.0)
    # # energy = Energy(kernel=kernel, device="cpu")
    # # inner = L2InnerProduct()
    # # stepper = ProjectedEuler(step_size=2e-3, L0=total_length(curve0.points, curve0.closed), anchor="centroid", fix_endpoints=False)
    # # sim = GradientFlow(energy, inner, stepper, T=10000, verbose=True)

    # # energy.grad_check(curve0, perturbation=Curve(np.random.randn(*curve0.points.shape)*1e-6, closed=False))
    # # traj = sim.generate_traj(curve0)
    # # fname = save_traj(traj, base="outputs/trefoil_traj", compressed=True)
    # # #traj = load_traj("outputs/lissajous_traj_004.npz")
    # # light_traj = sample_every_kth_frame(traj, k=100, include_last=True)
    # # visualize_trajectory(light_traj, closed=False, show_vertices=True, fps=23)


    #NOTE: USE L-BFGS FROM TORCH!!!