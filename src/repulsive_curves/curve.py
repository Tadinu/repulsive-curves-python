"""
Classes for representing a discrete polygonal curve in R^3 whose vertex 
coordinates may be updated during gradient descent, while the edge list 
and other data remain fixed.
"""
from __future__ import annotations

from pathlib import Path

from dataclasses import dataclass
import numpy as np

from scipy.sparse import coo_matrix, csc_matrix, block_diag, eye, diags


# =======================================================
# Main Curve class
# =======================================================
class Curve:
    """
    Represents a discrete polygonal curve with n vertices, each in R^3.
    After creation, only the vertex coordinates may be changed.

    Attributes
    ----------
    points : np.ndarray, shape (n, 3)
        Current vertex coordinates. Each row i (where i ranges from 0 to n-1) in the array gives the
        coordinates of vertex i. The curve is formed by the vertices (rows) in order.
    connectivity : CurveConnectivity
        Fixed connectivity of the curve.
    constraints : CurveConstraints
        Constraint data associated with the curve.
    matrices : CurveMatrices
        Inner product matrices associated with the curve.
    """

    def __init__(self, points: np.ndarray, closed: bool = True):
        """
        Initialize a Curve from an array of vertex coordinates.

        Parameters
        ----------
        points : np.ndarray, shape (n, 3)
            Vertex coordinates of the polygonal curve.
        closed : bool, optional
            If True, the last vertex is connected back to the first; otherwise
            the curve is open.
        """

        points = np.array(points, dtype=np.float64, copy=True)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"Curve.__init__(): points array must have shape (n, 3), but got shape {points.shape}.")

        self._points = points
        self._connectivity = CurveConnectivity(n=points.shape[0], closed=bool(closed))
        self._constraints = CurveConstraints(self)
        self._matrices = CurveMatrices(self)

    @property
    def points(self) -> np.ndarray:
        return self._points

    @points.setter
    def points(self, new_points: np.ndarray) -> None:
        new_points = np.asarray(new_points, dtype=np.float64)
        if new_points.shape != self._points.shape:
            raise ValueError(f"Curve.points: points array must have shape {self._points.shape}, but got shape {new_points.shape}.")
        self._points[...] = new_points

    @property
    def connectivity(self) -> "CurveConnectivity":
        return self._connectivity

    @property
    def constraints(self) -> "CurveConstraints":
        return self._constraints

    @property
    def matrices(self) -> "CurveMatrices":
        return self._matrices

    @property
    def closed(self) -> bool:
        return self._connectivity.closed

    @property
    def n(self) -> int:
        return self._connectivity.n

    def copy(self) -> "Curve":
        return Curve(self._points, self._connectivity.closed)

    @classmethod
    def from_obj(cls, path) -> "Curve":
        """
        Build a Curve from a Blender-style .obj curve file.

        Expected .obj content:
          - vertex entries: v x y z
          - line entries:  l i j   (typically one per edge)

        The connectivity must describe a single polygonal chain.

        Vertex order is reconstructed from the edge list.
        """
        path = Path(path)

        verts = []
        edges = []

        with path.open("r", encoding="utf-8") as f:
            for raw in f:
                s = raw.strip()
                if not s or s.startswith("#"):
                    continue

                parts = s.split()
                tag = parts[0]

                if tag == "v":
                    if len(parts) < 4:
                        raise ValueError(f"Curve.from_obj(): bad vertex entry in {path}.")
                    verts.append([float(parts[1]), float(parts[2]), float(parts[3])])

                elif tag == "l":
                    if len(parts) < 3:
                        raise ValueError("Curve.from_obj(): each 'l' entry must reference at least 2 vertices.")

                    idx = [int(x) - 1 for x in parts[1:]]   # OBJ is 1-based

                    for a, b in zip(idx[:-1], idx[1:]):
                        edges.append((a, b))

        if not verts:
            raise ValueError(f"Curve.from_obj(): no vertices found in {path}.")
        if not edges:
            raise ValueError(f"Curve.from_obj(): no line connectivity found in {path}.")

        verts = np.asarray(verts, dtype=np.float64)
        n_total = len(verts)

        # Validate edge indices and build adjacency
        adj = {i: set() for i in range(n_total)}
        used = set()

        for a, b in edges:
            if not (0 <= a < n_total and 0 <= b < n_total):
                raise ValueError("Curve.from_obj(): line entry references a vertex index out of range.")
            if a == b:
                raise ValueError("Curve.from_obj(): self-edge encountered in .obj connectivity.")

            adj[a].add(b)
            adj[b].add(a)
            used.add(a)
            used.add(b)

        if not used:
            raise ValueError("Curve.from_obj(): connectivity uses no vertices.")

        used = sorted(used)
        deg = {i: len(adj[i]) for i in used}

        bad = [i for i in used if deg[i] not in (1, 2)]
        if bad:
            raise ValueError(
                "Curve.from_obj(): connectivity is not a single polygonal chain "
                f"(vertices with invalid degree: {[i + 1 for i in bad]})."
            )

        endpoints = [i for i in used if deg[i] == 1]

        if len(endpoints) == 0:
            closed = True
            start = used[0]
        elif len(endpoints) == 2:
            closed = False
            start = endpoints[0]
        else:
            raise ValueError(
                "Curve.from_obj(): connectivity is not a single open/closed polygonal chain "
                f"(found {len(endpoints)} endpoints)."
            )

        # Reconstruct vertex order by walking the chain/cycle
        order = []
        visited_vertices = set()
        visited_edges = set()

        prev = None
        curr = start

        while True:
            order.append(curr)
            visited_vertices.add(curr)

            nbrs = adj[curr]
            candidates = [j for j in nbrs if j != prev]

            next_vertex = None
            for j in candidates:
                e = (curr, j) if curr < j else (j, curr)
                if e not in visited_edges:
                    next_vertex = j
                    visited_edges.add(e)
                    break

            if next_vertex is None:
                break

            prev, curr = curr, next_vertex

            if closed and curr == start:
                break

        # Check that all used vertices and all edges were traversed exactly as one chain/cycle
        undirected_edges = {(a, b) if a < b else (b, a) for a, b in edges}

        if visited_edges != undirected_edges:
            raise ValueError("Curve.from_obj(): connectivity is disconnected or branches.")
        if set(order) != set(used):
            raise ValueError("Curve.from_obj(): failed to recover a single vertex ordering from connectivity.")

        points = verts[np.asarray(order, dtype=np.int64)]
        return cls(points, closed=closed)

    def to_obj(self, path) -> None:
        """
        Save this Curve as a Blender-style .obj curve file.

        Writes:
          - one 'v' entry per vertex
          - one 'l i j' entry per edge
        """
        path = Path(path)

        with path.open("w", encoding="utf-8", newline="\n") as f:
            f.write("# Curve exported by Curve.to_obj()\n")

            for x, y, z in self.points:
                f.write(f"v {x:.17g} {y:.17g} {z:.17g}\n")

            for i in range(1, self.n):
                f.write(f"l {i} {i+1}\n")

            if self.closed:
                f.write(f"l {self.n} 1\n")



@dataclass(frozen=True, init=False)
class CurveConnectivity:
    """
    Describes the connectivity of a polygonal curve with n vertices.
    Attributes cannot be modified after object creation.
    Each CurveConnectivity object is attached to a parent Curve.

    Attributes
    ----------
    n : int
        Number of vertices.
    closed : bool
        Whether the curve is closed.
    edges : np.ndarray, shape (m, 2), dtype int64
        Edge list of the curve. Each row (i0, i1) represents an edge connecting 
        vertex i0 to vertex i1 (vertices are zero-indexed).
            - If closed=True: m = n, edges are (0,1), (1,2), ..., (n-1,0)
            - If closed=False: m = n-1, edges are (0,1), ..., (n-2,n-1)
    nonadj_edge_pairs : np.ndarray, shape (p, 2), dtype int64
        All ordered pairs (I, J) of nonadjacent edges, where I and J are row indices in 
        the curve's edge list. 
    """
    n: int
    closed: bool
    edges: np.ndarray
    nonadj_edge_pairs: np.ndarray

    def __init__(self, n: int, closed: bool = True):
        n = int(n)
        closed = bool(closed)

        if n < 2:
            raise ValueError("CurveConnectivity.__init__(): need at least 2 vertices.")
        if closed and n < 3:
            raise ValueError("CurveConnectivity.__init__(): closed curve requires at least 3 vertices.")

        if closed:
            i = np.arange(n, dtype=np.int64)
            edges = np.column_stack((i, (i + 1) % n)).astype(np.int64, copy=False)
        else:
            i = np.arange(n - 1, dtype=np.int64)
            edges = np.column_stack((i, i + 1)).astype(np.int64, copy=False)

        e0 = edges[:, 0]
        e1 = edges[:, 1]

        # (m, m) adjacency matrix of edges: share at least one endpoint
        adj = (
            (e0[:, None] == e0[None, :]) |
            (e0[:, None] == e1[None, :]) |
            (e1[:, None] == e0[None, :]) |
            (e1[:, None] == e1[None, :])
        )

        I, J = np.where(~adj)
        nonadj_edge_pairs = np.column_stack((I, J)).astype(np.int64, copy=False)

        # Make stored arrays read-only too
        edges.setflags(write=False)
        nonadj_edge_pairs.setflags(write=False)

        object.__setattr__(self, "n", n)
        object.__setattr__(self, "closed", closed)
        object.__setattr__(self, "edges", edges)
        object.__setattr__(self, "nonadj_edge_pairs", nonadj_edge_pairs)

class CurveConstraints:
    """
    Constraint helper attached to a parent Curve.

    Stored reference data (computed once from the initial curve):
      - x0   : target barycenter point in R^3
      - ell0 : target edge lengths, one per edge

    Public methods:
      - phi()
      - jacobian()
    """

    def __init__(self, curve):
        self._curve = curve
        points = curve.points
        edges = curve.connectivity.edges

        i = edges[:, 0]
        ip1 = edges[:, 1]

        ell0 = np.linalg.norm(points[ip1]-points[i], axis=1)
        if np.any(ell0 <= 1e-12):
            raise ValueError("CurveConstraints.__init__(): degenerate edge length in initial curve.")

        mid0 = 0.5 * (points[i] + points[ip1])

        # Actual center of mass / barycenter point of the initial curve
        x0 = (ell0[:, None] * mid0).sum(axis=0) / np.sum(ell0)

        # Make stored arrays read-only
        self._x0 = x0.copy()
        self._x0.setflags(write=False)
        self._ell0 = ell0.copy()
        self._ell0.setflags(write=False)

    @property
    def curve(self):
        return self._curve

    @property
    def x0(self) -> np.ndarray:
        return self._x0

    @property
    def ell0(self) -> np.ndarray:
        return self._ell0

    def phi(self, eps: float = 1e-12) -> np.ndarray:
        """
        Constraint vector:
          first 3 entries: barycenter constraint
          remaining m entries: edge-length constraints
        """
        P = np.asarray(self.curve.points, dtype=np.float64)
        edges = self.curve.connectivity.edges

        i = edges[:, 0]
        ip1 = edges[:, 1]

        ell = np.linalg.norm(P[ip1]-P[i], axis=1)
        if np.any(ell <= eps):
            raise ValueError("CurveConstraints.phi(): degenerate edge length in phi().")

        mid = 0.5 * (P[i] + P[ip1])

        phi_bc = (ell[:, None] * (mid - self.x0[None, :])).sum(axis=0)
        phi_len = self.ell0 - ell

        return np.concatenate([phi_bc, phi_len])

    def jacobian(self, eps: float = 1e-12) -> csc_matrix:
        """
        Jacobian C = dPhi(curve), shape (m+3, 3n),
        where m = number of edges.

        Blocked variable ordering:
            [x_x(0..n-1), x_y(0..n-1), x_z(0..n-1)].
        """
        P = np.asarray(self.curve.points, dtype=np.float64)
        edges = self.curve.connectivity.edges
        n = self.curve.connectivity.n

        m = edges.shape[0]

        i = edges[:, 0]
        ip1 = edges[:, 1]

        ell = np.linalg.norm(P[ip1] - P[i], axis=1)
        if np.any(ell <= eps):
            raise ValueError("CurveConstraints.jacobian(): degenerate edge length in jacobian().")

        t = (P[ip1] - P[i]) / ell[:, None]
        mid = 0.5 * (P[i] + P[ip1])
        m1 = mid - self.x0[None, :]

        rows_list = []
        cols_list = []
        data_list = []

        for coord in range(3):
            rows_list.append(np.full(m, coord))
            cols_list.append(coord * n + i)
            data_list.append(0.5 * ell)

            rows_list.append(np.full(m, coord))
            cols_list.append(coord * n + ip1)
            data_list.append(0.5 * ell)

        for k in range(3):
            for c in range(3):
                rows_list.append(np.full(m, k))
                cols_list.append(c * n + ip1)
                data_list.append(m1[:, k] * t[:, c])

                rows_list.append(np.full(m, k))
                cols_list.append(c * n + i)
                data_list.append(-m1[:, k] * t[:, c])

        edge_rows = 3 + np.arange(m)

        for k in range(3):
            rows_list.append(edge_rows)
            cols_list.append(k * n + i)
            data_list.append(+t[:, k])

            rows_list.append(edge_rows)
            cols_list.append(k * n + ip1)
            data_list.append(-t[:, k])

        rows = np.concatenate(rows_list)
        cols = np.concatenate(cols_list)
        data = np.concatenate(data_list)

        C = coo_matrix((data, (rows, cols)), shape=(m + 3, 3 * n))
        C.sum_duplicates()
        return C.tocsc()


class CurveMatrices:
    """
    Inner product / preconditioner matrix helper attached to a parent curve.
    """

    def __init__(self, curve):
        self._curve = curve

        self._raw_gradient_matrix: csc_matrix | None = None
        self._vector_mass_matrix: csc_matrix | None = None
        self._vector_stiffness_matrix: csc_matrix | None = None

    @property
    def curve(self):
        return self._curve

    def raw_gradient_matrix(self) -> csc_matrix:
        """
        Identity on R^{3n}.
        Same for open and closed curves.
        """
        if self._raw_gradient_matrix is None:
            self._raw_gradient_matrix = eye(3*self.curve.connectivity.n, format="csc")
        return self._raw_gradient_matrix

    def scalar_mass_matrix(self) -> csc_matrix:
        """
        Scalar P1 finite element mass matrix on the curve.
        """
        points = self.curve.points
        n = self.curve.connectivity.n

        i = self.curve.connectivity.edges[:, 0]
        ip1 = self.curve.connectivity.edges[:, 1]

        ell = np.linalg.norm(points[ip1] - points[i], axis=1)

        diag = np.zeros(n, dtype=np.float64)
        diag[:-1] += ell[:n-1] / 3.0
        diag[1:]  += ell[:n-1] / 3.0
        off = ell[:n-1] / 6.0

        M = diags([off, diag, off], offsets=[-1, 0, 1], shape=(n, n), format="lil")

        if self.curve.connectivity.closed:
            M[0, 0]   += ell[-1] / 3.0
            M[-1, -1] += ell[-1] / 3.0
            M[0, -1]  += ell[-1] / 6.0
            M[-1, 0]  += ell[-1] / 6.0

        return M.tocsc()

    def vector_mass_matrix(self) -> csc_matrix:
        """
        Block mass matrix on R^{3n}.
        """
        if self._vector_mass_matrix is None:
            M = self.scalar_mass_matrix()
            self._vector_mass_matrix = block_diag([M, M, M], format="csc")
        return self._vector_mass_matrix

    def scalar_stiffness_matrix(self) -> csc_matrix:
        """
        Scalar stiffness / weak Laplacian matrix.
        """
        points = self.curve.points
        n = self.curve.connectivity.n

        i = self.curve.connectivity.edges[:, 0]
        ip1 = self.curve.connectivity.edges[:, 1]

        ell = np.linalg.norm(points[ip1] - points[i], axis=1)

        diag = np.zeros(n, dtype=np.float64)
        diag[:-1] += 1.0 / ell[:n-1]
        diag[1:]  += 1.0 / ell[:n-1]
        off = -1.0 / ell[:n-1]

        K = diags([off, diag, off], offsets=[-1, 0, 1], shape=(n, n), format="lil")

        if self.curve.connectivity.closed:
            K[0, 0]   += 1.0 / ell[-1]
            K[-1, -1] += 1.0 / ell[-1]
            K[0, -1]  += -1.0 / ell[-1]
            K[-1, 0]  += -1.0 / ell[-1]

        return K.tocsc()

    def vector_stiffness_matrix(self) -> csc_matrix:
        """
        Block H1-type metric matrix on R^{3n},
        built from the scalar stiffness matrix.
        """
        if self._vector_stiffness_matrix is None:
            K = self.scalar_stiffness_matrix()
            self._vector_stiffness_matrix = block_diag([K, K, K], format="csc")
        return self._vector_stiffness_matrix

    def L2_norm(self, points_flat: np.ndarray) -> float:
        """
        Reporting / stopping norm:
            sqrt(g^T M g)
        where M is the curve's vector mass matrix.
        """
        Mbar = self.vector_mass_matrix()
        val = float(points_flat @ (Mbar @ points_flat))

        if val < 0.0 and abs(val) < 1e-12:
            val = 0.0

        return np.sqrt(val)





