from __future__ import annotations
from dataclasses import dataclass
from abc import ABC, abstractmethod
import numpy as np
import scipy # (not used currently, but may be useful for future enhancements)
import sys
import matplotlib.pyplot as plt
import plotly.graph_objects as go

# Set numpy to use double precision
np.set_printoptions(precision=15)




# ====================================================
# Representation of a discrete (polygonal) curve
# ====================================================
@dataclass
class Curve:
    points: np.ndarray  # size (N,dim) where N is number of vertices (points) and dim is dimension; ordering of rows dictates connectivity
                        # (points should not repeat)
    closed: bool = True # whether the curve is closed (last vertex connects to first)
    distance_matrix: np.ndarray = None  # size (N,N) distance matrix between points
    

    def __init__(self, points: np.ndarray, closed: bool = True):
        # Copy points to ensure they aren't modified outside
        pts = points.astype(np.float64)  # Ensure double precision
        
        # Compute distance matrix once
        diffs = pts[:, None, :] - pts[None, :, :]    # shape (N, N, dim)
        D = np.linalg.norm(diffs, axis=-1)           # shape (N, N)


        # check for duplicates (zero distance off-diagonal)
        if np.any((D == 0.0) & (~np.eye(D.shape[0], dtype=bool))):
            sys.exit("Some points on the curve are too close together.")

        # Save fields (freeze points and distances)
        pts.setflags(write=False)
        D.setflags(write=False)

        self.points = pts
        self.closed = closed
        self.distance_matrix = D

    def copy(self) -> "Curve":
        return Curve(self.points.copy(), self.closed)

    @property
    def N(self) -> int:
        return self.points.shape[0]

    @property
    def dim(self) -> int:
        return self.points.shape[1]

    def edges(self) -> np.ndarray: # returns (num_edges,2) array where each row represents an edge (i,j) between vertices points[i] and points[j]
        N = self.N
        num_edges = N if self.closed else N - 1
        return np.array([(i, (i + 1) % N) for i in range(num_edges)], dtype=int)
    




# ===================
# Energy kernels
# ===================

# ---------- Kernel interface ----------
class Kernel(ABC):
    """Point–point kernel k(x_i,x_j), and its gradient w.r.t. vertex x_p (i,j, and p are vertex indices of a specified curve)."""

    @abstractmethod
    def value(self, curve: Curve, i: int, j: int) -> float: ...

    @abstractmethod
    def grad(self, curve: Curve, i: int, j: int, p: int) -> np.ndarray:
        """∂/∂x_p k(x_i,x_j) — returns size (dim,)"""
        ...

# Coulomb kernel k(x_i,x_j) = |x_i-x_j|^{-alpha}
@dataclass
class CoulombKernel(Kernel):
    alpha: float = 0.5

    def value(self, curve, i, j):
        D = curve.distance_matrix
        return D[i, j]**(-self.alpha)
    
    def grad(self, curve, i, j, p):
        pts = curve.points
        D = curve.distance_matrix
        if p != i and p != j:  # not involved
            return np.zeros(curve.dim, dtype=pts.dtype)
        x, y = pts[i], pts[j]
        coeff = -self.alpha * D[i, j]**(-self.alpha - 2)
        return coeff * (x - y) if p == i else -coeff * (x - y)
    




# =====================
# Helper functions
# =====================

# discrete kernel k̂(I,J) as defined in "Repulsive Curves" paper
def _discrete_kernel(kernel: Kernel, curve: Curve, I, J) -> float: # I and J are edges (i0,i1) and (j0,j1) of the curve
    i0, i1 = I; j0, j1 = J
    return 0.25 * (
        kernel.value(curve, i0, j0) + kernel.value(curve, i0, j1) +
        kernel.value(curve, i1, j0) + kernel.value(curve, i1, j1)
    )

# ∂/∂x_p of the discrete kernel (treat k̂ as a function of x_i0, x_i1, x_j0, and x_j1) — returns (dim,)
def _discrete_kernel_grad(kernel: Kernel, curve: Curve, I, J, p: int) -> np.ndarray:
    i0, i1 = I; j0, j1 = J
    return 0.25 * (
        kernel.grad(curve, i0, j0, p) + kernel.grad(curve, i0, j1, p) +
        kernel.grad(curve, i1, j0, p) + kernel.grad(curve, i1, j1, p)
    )

# ∂/∂x_p of edge length |x_i - x_j| — returns (dim,) 
def _grad_edge_length(curve: Curve, i: int, j: int, p: int) -> np.ndarray: 
    # ∂|x_i - x_j| / ∂x_p
    pts = curve.points
    D = curve.distance_matrix
    if p != i and p != j:  # not involved
        return np.zeros(curve.dim, dtype=pts.dtype)
    x, y = pts[i], pts[j]
    return (x - y) / D[i, j] if p == i else -(x - y) / D[i, j]

    



# ===============================================
# (Discrete) Energy functionals on curves
# ===============================================

# ---------- Energy interface ----------
class Energy(ABC):
    """Point–point kernel k(x_i,x_j), and its gradient w.r.t. vertex x_p (i,j, and p are vertex indices of a specified curve)."""

    @abstractmethod
    def value(self, curve: Curve) -> float: ...

    @abstractmethod
    def grad(self, curve: Curve) -> np.ndarray:
        """Return array of shape (N, dim)."""

# ---------- Energy scaffold that uses (Kernel, Quadrature) ----------
@dataclass
class PairwiseEdgeEnergy(Energy):
    kernel: Kernel

    def value(self, curve: Curve) -> float:
        pts = curve.points
        edges = curve.edges()
        D = curve.distance_matrix
        E = 0.0
        for I in edges:
            for J in edges:
                i0, i1 = I
                j0, j1 = J
                is_adjacent = (i0==j0) or (i0==j1) or (i1==j0) or (i1==j1)
                # skip adjacent edges
                if is_adjacent:
                    continue

                lenI = D[i0, i1]
                lenJ = D[j0, j1]

                E += _discrete_kernel(self.kernel, curve, I, J) * lenI * lenJ
        return float(E)

    def grad(self, curve: Curve) -> np.ndarray:
        pts = curve.points
        N = curve.N
        dim = curve.dim
        edges = curve.edges()
        D = curve.distance_matrix
        g = np.zeros_like(pts)
        for p in range(N):
            gp = np.zeros(dim, dtype=pts.dtype)
            for I in edges:
                for J in edges:
                    i0, i1 = I
                    j0, j1 = J
                    is_adjacent = (i0==j0) or (i0==j1) or (i1==j0) or (i1==j1)
                    # skip adjacent edges
                    if is_adjacent:
                        continue

                    lenI = D[i0, i1]
                    lenJ = D[j0, j1]
                    dlenI = _grad_edge_length(curve, i0, i1, p)
                    dlenJ = _grad_edge_length(curve, j0, j1, p) 

                    gp += _discrete_kernel_grad(self.kernel, curve, I, J, p) * lenI  * lenJ
                    gp += _discrete_kernel(self.kernel, curve, I, J)         * dlenI * lenJ
                    gp += _discrete_kernel(self.kernel, curve, I, J)         * lenI  * dlenJ
            g[p] = gp
        return g
    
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

    














# ==========================
# Torch vectorized energy
# ==========================
import torch

def _topology_from_curve_np(curve: Curve):
    """
    Build static topology-only arrays from Curve (NumPy).
    Returns (e0, e1, mask) with shapes (M,), (M,), (M,M).
    """
    E = curve.edges().astype(np.int64)         # (M,2)
    e0 = E[:, 0]
    e1 = E[:, 1]
    # adjacency if share any endpoint
    adj = (
        (e0[:, None] == e0[None, :]) |
        (e0[:, None] == e1[None, :]) |
        (e1[:, None] == e0[None, :]) |
        (e1[:, None] == e1[None, :])
    )
    mask = ~adj
    return e0, e1, mask


class CoulombKernelTorch:
    """
    k(x_p, x_q) = ||x_p - x_q||^{-alpha}, computed in Torch (differentiable).
    """
    def __init__(self, alpha: float = 0.5, eps: float = 1e-18):
        self.alpha = float(alpha)
        self.eps = float(eps)

    def vertex_kernel(self, P: torch.Tensor) -> torch.Tensor:
        # P: (N,dim) float64 tensor
        diff = P[:, None, :] - P[None, :, :]            # (N,N,dim)
        r = torch.linalg.norm(diff, dim=-1).clamp_min(self.eps)  # (N,N)
        return r.pow(-self.alpha)                       # (N,N)


@dataclass
class PairwiseEdgeEnergyTorch(Energy):
    """
    Torch-backed, vectorized edge–edge energy with reverse-mode autodiff.
    Conforms to your Energy interface so GradientFlow works unchanged.

    Construct with a reference curve to fix topology (N, closed).
    You can then call value()/grad() on any Curve with the same N/closed.
    """
    alpha: float = 0.5
    device: str | None = None

    # internal (filled by from_curve)
    _N: int = 0
    _closed: bool = True
    _e0_t: torch.Tensor = None
    _e1_t: torch.Tensor = None
    _mask_t: torch.Tensor = None
    _kernel: CoulombKernelTorch = None
    _torch_device: torch.device = None

    @classmethod
    def from_curve(cls, curve_ref: Curve, alpha: float = 0.5, device: str | None = None):
        """
        Build once from a reference Curve (fixes topology).
        """
        obj = cls(alpha=alpha, device=device)
        obj._N = int(curve_ref.N)
        obj._closed = bool(curve_ref.closed)
        obj._kernel = CoulombKernelTorch(alpha=alpha)

        # choose device
        if device is None:
            obj._torch_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            obj._torch_device = torch.device(device)

        # precompute topology (NumPy -> Torch)
        e0_np, e1_np, mask_np = _topology_from_curve_np(curve_ref)
        obj._e0_t  = torch.as_tensor(e0_np,  dtype=torch.long,  device=obj._torch_device)
        obj._e1_t  = torch.as_tensor(e1_np,  dtype=torch.long,  device=obj._torch_device)
        obj._mask_t= torch.as_tensor(mask_np, dtype=torch.bool, device=obj._torch_device)
        return obj

    # ---------- internal vectorized energy on Torch ----------
    def _energy_torch(self, P_t: torch.Tensor) -> torch.Tensor:
        """
        Vectorized scalar energy:
        E = sum_{I,J nonadj} (1/4 * sum over endpoints Kvv) * |I| * |J|
        """
        assert P_t.ndim == 2 and P_t.shape[0] == self._N, "Point array N must match topology."
        e0, e1, mask = self._e0_t, self._e1_t, self._mask_t

        # Edge lengths: L_i = ||x_{e1[i]} - x_{e0[i]}||
        L = torch.linalg.norm(P_t[e0] - P_t[e1], dim=-1)          # (M,)

        # Vertex–vertex kernel Kvv (N,N)
        Kvv = self._kernel.vertex_kernel(P_t)

        # Edge–edge 4-corner kernel (M,M) via advanced indexing (fully vectorized)
        KIJ = 0.25 * (
            Kvv[e0[:, None], e0[None, :]] +
            Kvv[e0[:, None], e1[None, :]] +
            Kvv[e1[:, None], e0[None, :]] +
            Kvv[e1[:, None], e1[None, :]]
        )

        # Quadrature weights: outer product of edge lengths
        Louter = L[:, None] * L[None, :]                            # (M,M)

        # Apply non-adjacency mask and sum
        E = (KIJ * Louter * mask).sum()
        return E

    # ---------- Energy API (works with your GradientFlow) ----------
    def value(self, curve: Curve) -> float:
        P_t = torch.as_tensor(curve.points, dtype=torch.double, device=self._torch_device)
        with torch.no_grad():
            E = self._energy_torch(P_t)
        return float(E.item())

    def grad(self, curve: Curve) -> np.ndarray:
        # Make a leaf tensor with grad
        P_t = torch.as_tensor(curve.points, dtype=torch.double, device=self._torch_device).clone().detach().requires_grad_(True)
        E = self._energy_torch(P_t)
        E.backward()
        G = P_t.grad.detach().cpu().numpy()  # (N,dim)
        return G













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
    step_size: float = 1e-2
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
    T: int = 100
    verbose: bool = True

    def generate_traj(self, curve0: Curve) -> np.ndarray:
        traj = np.empty((self.T + 1, curve0.N, curve0.dim), dtype=curve0.points.dtype)
        curve = curve0.copy()
        traj[0] = curve.points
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
        np.savez_compressed(cand, traj=traj)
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
        return np.load(path)["traj"]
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
    N = 80
    pts = trefoil_points(N)
    curve0 = Curve(pts, closed=False)

    energy = PairwiseEdgeEnergyTorch.from_curve(curve0, alpha=2, device=None)
    inner = L2InnerProduct()
    stepper = ProjectedEuler(step_size=2e-3, L0=total_length(curve0.points, curve0.closed), anchor="centroid", fix_endpoints=False)
    sim = GradientFlow(energy, inner, stepper, T=10000, verbose=True)

    energy2 = PairwiseEdgeEnergy(kernel=CoulombKernel(alpha=2))
    energy2.grad_check(curve0, perturbation=Curve(np.random.randn(*curve0.points.shape)*1e-6, closed=False))
    traj = sim.generate_traj(curve0)
    fname = save_traj(traj, base="outputs/trefoil_traj", compressed=True)
    #traj = load_traj("outputs/lissajous_traj_004.npz")
    light_traj = sample_every_kth_frame(traj, k=100, include_last=True)
    visualize_trajectory(light_traj, closed=False, show_vertices=True, fps=23)


    #NOTE: USE L-BFGS FROM TORCH!!!