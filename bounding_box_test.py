from __future__ import annotations

import math
from pathlib import Path


def global_obj_vertex_bounds(root_folder: str):
    """
    Recursively scan root_folder for .obj files and compute global bounds over all vertices.

    Returns:
        (minx, maxx, miny, maxy, minz, maxz), total_vertices, total_files_used
    """
    root = Path(root_folder)
    if not root.exists():
        raise FileNotFoundError(f"Folder not found: {root_folder}")
    if not root.is_dir():
        raise NotADirectoryError(f"Not a folder: {root_folder}")

    minx = miny = minz = math.inf
    maxx = maxy = maxz = -math.inf
    total_vertices = 0
    total_files_used = 0

    for path in root.rglob("*.obj"):  # recursive, ignores other extensions
        used_this_file = False

        with path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                # OBJ vertex position lines begin with "v " (not "vt", "vn", "vp")
                if line.startswith("v "):
                    parts = line.split()
                    if len(parts) < 4:
                        continue
                    try:
                        x = float(parts[1])
                        y = float(parts[2])
                        z = float(parts[3])
                    except ValueError:
                        continue

                    minx = min(minx, x); maxx = max(maxx, x)
                    miny = min(miny, y); maxy = max(maxy, y)
                    minz = min(minz, z); maxz = max(maxz, z)

                    total_vertices += 1
                    used_this_file = True

        if used_this_file:
            total_files_used += 1

    if total_vertices == 0:
        raise ValueError("No vertex lines ('v x y z') found in any .obj file under that folder.")

    return (minx, maxx, miny, maxy, minz, maxz), total_vertices, total_files_used


if __name__ == "__main__":
    folder = r"C:\Users\fabri\Downloads\KnotDatasets"  # <-- set this
    bounds, n_verts, n_files = global_obj_vertex_bounds(folder)

    minx, maxx, miny, maxy, minz, maxz = bounds
    print(f"OBJ files used: {n_files}")
    print(f"Total vertices: {n_verts}")
    print("Global bounds:")
    print(f"  x: [{minx}, {maxx}]")
    print(f"  y: [{miny}, {maxy}]")
    print(f"  z: [{minz}, {maxz}]")
