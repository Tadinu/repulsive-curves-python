import numpy as np
import plotly.graph_objects as go
import sys
import scipy # (not used currently, but may be useful for future enhancements)

# ======================================================
# Core functions
# ======================================================
def build_edges(N, closed=True):
    numEdges = N if closed else N-1 
    edges = [(i, (i+1)%N) for i in range(numEdges)]
    return np.array(edges)

def distance_matrix(points):
    N = points.shape[0]
    D = np.zeros((N, N))
    for i in range(N):
        for j in range(i+1, N):
            D[i, j] = np.linalg.norm(points[i] - points[j])
            if D[i, j] == 0.0:
                sys.exit("Some points on the curve are too close together.")
            D[j, i] = D[i, j]
    return D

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

def discrete_energy(edges, D, alpha=0.5):
    energy = 0.0
    for I in edges:
        for J in edges:
            is_adjacent = (I[0]==J[0]) or (I[0]==J[1]) or (I[1]==J[0]) or (I[1]==J[1])
            if not is_adjacent:
                kIJ = discrete_kernel(I, J, D, alpha)
                energy += kIJ * D[ I[0], I[1] ] * D[ J[0], J[1] ]
    return energy

def grad_kernel(points, pair, p, D, alpha=0.5):
    if p in pair:
        i, j = pair
        x, y = points[i], points[j]
        coeff = -alpha * D[i,j]**(-alpha - 2)
        return coeff * (x - y) if i == p else -coeff * (x - y)
    else:
        return np.zeros(points.shape[1])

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
    if p in edge:
        i, j = edge
        x, y = points[i], points[j]
        return (x - y) / D[i,j] if i == p else -(x - y) / D[i,j]
    else:
        return np.zeros(points.shape[1])

def curve_partial_derivative(points, edges, p, D, alpha=0.5):
    grad_p = np.zeros(3)
    for (i1, i2) in edges:
        for (j1, j2) in edges:
            is_adjacent = (i1==j1) or (i1==j2) or (i2==j1) or (i2==j2)
            if not is_adjacent:
                kIJ = discrete_kernel((i1,i2), (j1,j2), D, alpha)
                dkIJ_dp = grad_discrete_kernel(points, (i1,i2), (j1,j2), p, D, alpha)
                edge_len_J = D[j1, j2]
                edge_len_I = D[i1, i2]
                dlenI_dp = grad_edge_length(points, (i1,i2), p, D)
                dlenJ_dp = grad_edge_length(points, (j1,j2), p, D)
                grad_p += dkIJ_dp * edge_len_I * edge_len_J
                grad_p += kIJ * dlenI_dp * edge_len_J
                grad_p += kIJ * edge_len_I * dlenJ_dp
    return grad_p


def compute_gradient(points, edges, D, alpha=0.5):
    N = points.shape[0]
    grad = [curve_partial_derivative(points, edges, p, D, alpha=alpha) for p in range(N)]
    return np.array(grad)

def gradient_flow(points, edges, alpha=0.5, step_size=1e-2, T=100):
    N, k = points.shape
    traj = np.empty((T+1, N, k), dtype=points.dtype)
    traj[0] = points
    for t in range(1, T+1):
        D = distance_matrix(traj[t-1])
        grad = compute_gradient(traj[t-1], edges, D, alpha=alpha)
        traj[t] = traj[t-1] - step_size * grad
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
    t = np.linspace(0, 3*np.pi/2, N, endpoint=False)
    x = np.cos(t)
    y = np.sin(t)
    z = 0
    return np.stack([x, y, z], axis=1)

def arc_points(N=200):
    t = np.linspace(0, 2*np.pi, N, endpoint=False)
    x = (2 + np.cos(3*t)) * np.cos(2*t)
    y = (2 + np.cos(3*t)) * np.sin(2*t)
    z = np.sin(3*t)
    return np.stack([x, y, z], axis=1)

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
    """
    traj : (P, N, 3) array, P frames over time
    closed : connect last point to first each frame
    show_vertices : draw little spheres (markers) at each vertex
    vertex_size : marker size (pixels)
    vertex_color : marker color
    line_width : line width
    line_color : line color
    frame_ms : animation frame duration (ms) [ignored if fps is given]
    fps : frames per second (overrides frame_ms if not None)
    pad_fraction : fraction of cube size to pad each side
    """
    if fps is not None and fps > 0:
        frame_ms = int(1000 / fps)

    P, N, _ = traj.shape

    # --- Compute a global cube range and lock all axes to it ---
    xyz_min = traj.min(axis=(0, 1))
    xyz_max = traj.max(axis=(0, 1))
    span = xyz_max - xyz_min
    R = 0.5 * float(span.max())               # half of the largest span
    if R == 0.0:
        R = 1.0                               # fallback to avoid degenerate ranges
    center = (xyz_min + xyz_max) / 2.0
    # optional padding
    R *= (1.0 + pad_fraction)
    rx = [float(center[0] - R), float(center[0] + R)]
    ry = [float(center[1] - R), float(center[1] + R)]
    rz = [float(center[2] - R), float(center[2] + R)]

    def close_curve(curve):
        return np.vstack([curve, curve[0]]) if closed else curve

    # --- Build frames ---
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

    # --- Initial traces ---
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

    # --- Figure with locked, equal axis ranges ---
    fig = go.Figure(
        data=init_traces,
        layout=go.Layout(
            scene=dict(
                xaxis=dict(range=rx, autorange=False),
                yaxis=dict(range=ry, autorange=False),
                zaxis=dict(range=rz, autorange=False),
                aspectmode="cube",  # equal scale in screen space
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

    # Slider (optional)
    fig.update_layout(
        sliders=[{
            "steps": [
                {"args": [[str(t)], {"frame": {"duration": 0, "redraw": True},
                                     "mode": "immediate"}],
                 "label": str(t), "method": "animate"}
                for t in range(P)
            ],
            "currentvalue": {"prefix": "Iteration: "}
        }]
    )

    fig.show()



# ======================================================
# Example run
# ======================================================
if __name__ == "__main__":
    N = 30         # number of discretization points

    points = trefoil_points(N)
    # traj = trefoil_animation_test(points, step_size=1e-5, T=100)
    edges = build_edges(N, closed=True)
    traj = gradient_flow(points, edges, alpha=0.5, step_size=1e-2, T=100)

    # print("traj shape:", traj.shape)
    # print("Any NaN?", np.isnan(traj).any())
    # print("Any inf?", np.isinf(traj).any())
    # print("First few coords:\n", traj[0][:5])

    visualize_trajectory(traj, closed=True, show_vertices=True, vertex_size=4, vertex_color="rgb(30,144,255)", line_width=5, line_color="blue", fps=23)


