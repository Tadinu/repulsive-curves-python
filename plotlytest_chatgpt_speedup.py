import numpy as np
import plotly.graph_objects as go
import sys

# ======================================================
# Core functions
# ======================================================
def build_edges(N, closed=True):
    numEdges = N if closed else N-1 
    edges = [(i, (i+1)%N) for i in range(numEdges)]
    return np.array(edges, dtype=int)

# --------- Faster distance matrix (vectorized) ----------
def distance_matrix(points, eps=1e-12):
    X = points.astype(float, copy=False)
    diff = X[:, None, :] - X[None, :, :]
    D2 = np.einsum('ijk,ijk->ij', diff, diff)
    D = np.sqrt(D2 + eps*eps)      # prevents exact 0
    np.fill_diagonal(D, 0.0)
    return D

# --------- Precompute unordered non-adjacent edge pairs once ----------
def build_nonadjacent_pairs(edges):
    """
    Return arrays PI, PJ giving the indices into `edges` for all unordered
    non-adjacent pairs (upper triangle only).
    """
    m = len(edges)
    I, J = np.triu_indices(m, k=1)  # upper triangle, excludes (i,i)
    e = edges
    # share a vertex?
    adj = (e[I,0]==e[J,0]) | (e[I,0]==e[J,1]) | (e[I,1]==e[J,0]) | (e[I,1]==e[J,1])
    keep = ~adj
    return I[keep], J[keep]

def kernel(pair, D, alpha=0.5):
    i, j = pair
    return D[i,j]**(-alpha)

def discrete_kernel(edge1, edge2, D, alpha=0.5):
    i1, i2 = edge1
    j1, j2 = edge2
    return 0.25 * (
        kernel((i1, j1), D, alpha=alpha) + kernel((i1, j2), D, alpha=alpha) +
        kernel((i2, j1), D, alpha=alpha) + kernel((i2, j2), D, alpha=alpha)
    )

# --------- Energy using unordered pairs * 2 (same value as your double sum) ----------
def discrete_energy(edges, D, alpha=0.5, pairs=None):
    """
    Identical value to your ordered double loop (we sum each unordered pair once and *2).
    """
    e = edges
    if pairs is None:
        PI, PJ = build_nonadjacent_pairs(e)
    else:
        PI, PJ = pairs
    # edge lengths
    L = D[e[:,0], e[:,1]]
    energy = 0.0
    for a, b in zip(PI, PJ):
        I = (e[a,0], e[a,1])
        J = (e[b,0], e[b,1])
        kIJ = discrete_kernel(I, J, D, alpha)
        energy += 2.0 * kIJ * L[a] * L[b]   # *2 = account for (I,J) and (J,I)
    return energy

def grad_kernel(points, pair, p, D, alpha=0.5):
    d = points.shape[1]
    if p in pair:
        i, j = pair
        x, y = points[i], points[j]
        coeff = -alpha * D[i,j]**(-alpha - 2)
        return coeff * (x - y) if i == p else -coeff * (x - y)
    else:
        return np.zeros(d)

def grad_discrete_kernel(points, edge1, edge2, p, D, alpha=0.5):
    i1, i2 = edge1
    j1, j2 = edge2
    return 0.25 * (
        grad_kernel(points, (i1, j1), p, D, alpha=alpha) +
        grad_kernel(points, (i1, j2), p, D, alpha=alpha) +
        grad_kernel(points, (i2, j1), p, D, alpha=alpha) +
        grad_kernel(points, (i2, j2), p, D, alpha=alpha)
    )

def grad_edge_length(points, edge, p, D):
    d = points.shape[1]
    if p in edge:
        i, j = edge
        x, y = points[i], points[j]
        return (x - y) / D[i,j] if i == p else -(x - y) / D[i,j]
    else:
        return np.zeros(d)

# --------- Gradient per vertex using unordered pairs * 2 ----------
def curve_partial_derivative(points, edges, p, D, alpha=0.5, pairs=None):
    """
    Same formula as yours; we just loop unordered non-adjacent pairs and multiply contributions by 2.
    """
    e = edges
    d = points.shape[1]
    grad_p = np.zeros(d)
    if pairs is None:
        PI, PJ = build_nonadjacent_pairs(e)
    else:
        PI, PJ = pairs

    # prefetch edge lengths once
    L = D[e[:,0], e[:,1]]

    for a, b in zip(PI, PJ):
        i1, i2 = e[a]
        j1, j2 = e[b]
        # kernel + length pieces (same as your inner body)
        kIJ = discrete_kernel((i1,i2), (j1,j2), D, alpha)
        dkIJ_dp = grad_discrete_kernel(points, (i1,i2), (j1,j2), p, D, alpha)
        dlenI_dp = grad_edge_length(points, (i1,i2), p, D)
        dlenJ_dp = grad_edge_length(points, (j1,j2), p, D)
        term = (
            dkIJ_dp * L[a] * L[b]
            + kIJ * dlenI_dp * L[b]
            + kIJ * L[a] * dlenJ_dp
        )
        grad_p += 2.0 * term   # account for both (I,J) and (J,I)
    return grad_p

def compute_gradient(points, edges, D, alpha=0.5, pairs=None):
    N = points.shape[0]
    return np.array([
        curve_partial_derivative(points, edges, p, D, alpha=alpha, pairs=pairs)
        for p in range(N)
    ])

def gradient_flow(points, edges, alpha=0.5, step_size=1e-2, T=100, eps=0.0, pairs=None, verbose=True):
    N, k = points.shape
    traj = np.empty((T+1, N, k), dtype=points.dtype)
    traj[0] = points
    for t in range(1, T+1):
        D = distance_matrix(traj[t-1], eps=eps)           # recompute each step
        if not np.isfinite(D).all():
            if verbose:
                print(f"Numerical issue: non-finite distances at iter {t}. Returning truncated traj.")
            return traj[:t]

        grad = compute_gradient(traj[t-1], edges, D, alpha=alpha, pairs=pairs)
        if not np.isfinite(grad).all():
            if verbose:
                print(f"Numerical issue: non-finite gradient at iter {t}. Returning truncated traj.")
            return traj[:t]

        next_points = traj[t-1] - step_size * grad
        if not np.isfinite(next_points).all():
            if verbose:
                print(f"Numerical issue: non-finite points at iter {t}. Returning truncated traj.")
            return traj[:t]

        traj[t] = next_points
        if verbose:
            print(f"Iteration {t}/{T} complete.")
    return traj

def trefoil_animation_test(points, step_size=1e-2, T=100):
    N, k = points.shape
    traj = np.empty((T+1, N, k), dtype=points.dtype)
    traj[0] = points
    for t in range(1, T+1):
        traj[t] = 1.02 * traj[t-1] 
    return traj

# ======================================================
# Trefoil initializer
# ======================================================
def trefoil_points(N=200):
    t = np.linspace(0, 2*np.pi, N, endpoint=False)
    x = (2 + np.cos(3*t)) * np.cos(2*t)
    y = (2 + np.cos(3*t)) * np.sin(2*t)
    z = np.sin(3*t)
    return np.stack([x, y, z], axis=1)

def arc_points(N=200):
    t = np.linspace(0, 3*np.pi/2, N, endpoint=False)
    x = np.cos(t)
    y = np.sin(t)
    z = 0*x
    return np.stack([x, y, z], axis=1)

# --------- Visualization (unchanged except locked cube ranges) ----------
def visualize_trajectory(
    traj,
    closed=True,
    show_vertices=False,
    vertex_size=4,
    vertex_color="rgb(30,144,255)",   # DodgerBlue
    line_width=5,
    line_color="blue",
    frame_ms=100,
    fps=None,
    pad_fraction=0.05,                # extra padding around the cube (5%)
):
    if fps is not None and fps > 0:
        frame_ms = int(1000 / fps)

    P, N, _ = traj.shape

    xyz_min = traj.min(axis=(0, 1))
    xyz_max = traj.max(axis=(0, 1))
    span = xyz_max - xyz_min
    R = 0.5 * float(span.max())
    if R == 0.0:
        R = 1.0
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
        traces = [
            go.Scatter3d(
                x=curve[:, 0], y=curve[:, 1], z=curve[:, 2],
                mode="lines",
                line=dict(color=line_color, width=line_width),
                showlegend=False,
            )
        ]
        if show_vertices:
            verts = traj[t] if closed else curve
            traces.append(
                go.Scatter3d(
                    x=verts[:, 0], y=verts[:, 1], z=verts[:, 2],
                    mode="markers",
                    marker=dict(size=vertex_size, color=vertex_color, opacity=1.0),
                    showlegend=False,
                )
            )
        frames.append(go.Frame(data=traces, name=str(t)))

    curve0 = close_curve(traj[0])
    init_traces = [
        go.Scatter3d(
            x=curve0[:, 0], y=curve0[:, 1], z=curve0[:, 2],
            mode="lines",
            line=dict(color=line_color, width=line_width),
            showlegend=False,
        )
    ]
    if show_vertices:
        verts0 = traj[0] if closed else curve0
        init_traces.append(
            go.Scatter3d(
                x=verts0[:, 0], y=verts0[:, 1], z=verts0[:, 2],
                mode="markers",
                marker=dict(size=vertex_size, color=vertex_color, opacity=1.0),
                showlegend=False,
            )
        )

    fig = go.Figure(
        data=init_traces,
        layout=go.Layout(
            scene=dict(
                xaxis=dict(range=rx, autorange=False),
                yaxis=dict(range=ry, autorange=False),
                zaxis=dict(range=rz, autorange=False),
                aspectmode="cube",
            ),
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

    # 1) remove any existing button bars
    fig.layout.updatemenus = ()

    # 2) add exactly one bar with Play / Reverse / Pause
    frame_ms = int(round(1000/23))  # ~23 fps

    fig.update_layout(
        updatemenus=[dict(
            type="buttons",
            direction="left",
            x=0.0, y=1.12, xanchor="left", yanchor="top",
            pad=dict(r=10, t=10),
            buttons=[
                dict(  # Play forward from current
                    label="Play",
                    method="animate",
                    args=[None, dict(
                        frame=dict(duration=frame_ms, redraw=True),
                        transition=dict(duration=0),
                        fromcurrent=True,
                        mode="immediate",
                        direction="forward",
                    )]
                ),
                dict(  # Play reverse from current
                    label="Reverse",
                    method="animate",
                    args=[None, dict(
                        frame=dict(duration=frame_ms, redraw=True),
                        transition=dict(duration=0),
                        fromcurrent=True,
                        mode="immediate",
                        direction="reverse",
                    )]
                ),
                dict(  # Pause
                    label="Pause",
                    method="animate",
                    args=[[None], dict(
                        frame=dict(duration=0, redraw=False),
                        transition=dict(duration=0),
                        mode="immediate",
                    )]
                ),
            ],
        )]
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

# ======================================================
# Example run
# ======================================================
if __name__ == "__main__":
    N = 30
    points = arc_points(N)
    edges  = build_edges(N, closed=False)
    pairs  = build_nonadjacent_pairs(edges)    # precompute once

    # optional eps softening for stability (keeps functionality same if eps=0.0)
    traj = gradient_flow(points, edges, alpha=0.5, step_size=1e-3, T=500,
                        eps=1e-14, pairs=pairs, verbose=True)
    
    # fname = save_traj(traj, base="outputs/trefoil_traj", compressed=True)

    # traj = load_traj("outputs/trefoil_traj_003.npz")
    # light_traj = sample_every_kth_frame(traj, k=20, include_last=True)
    visualize_trajectory(traj, closed=False, show_vertices=True,
                         vertex_size=4, vertex_color="rgb(30,144,255)",
                         line_width=5, line_color="blue", fps=23)
