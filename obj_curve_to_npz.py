import numpy as np

def obj_vertices_to_npz_fast(obj_path: str, npz_path: str, key: str = "points"):
    """
    Read a Blender-style OBJ curve file and save vertices to NPZ.

    Behavior:
    - Skip initial comment lines starting with '#'
    - Read consecutive 'v ' lines into an array
    - Stop at the first 'l ' line (ignore all connectivity lines)
    - Save as np.savez(npz_path, points=<N x 3 float64>)
    """
    verts = []

    with open(obj_path, "r", encoding="utf-8", errors="ignore") as f:
        # skip initial comments
        for line in f:
            if not line.startswith("#"):
                break
        else:
            raise ValueError("OBJ contains no data lines.")

        # now: current 'line' is first non-# line; expect it to be a vertex
        while True:
            if line.startswith("v "):
                # fastest simple parse (x y z are next 3 tokens)
                parts = line.split()
                verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif line.startswith("l "):
                break  # stop at first connectivity line
            # ignore other line types if any, but keep going until 'l ' or EOF
            try:
                line = next(f)
            except StopIteration:
                break

    if not verts:
        raise ValueError("No vertices ('v ' lines) found before first 'l ' line.")

    pts = np.asarray(verts, dtype=np.float64)
    np.savez(npz_path, **{key: pts})


# Example:
# obj_vertices_to_npz_fast("curve.obj", "curve.npz")
if __name__ == "__main__":
    obj_vertices_to_npz_fast("freedman-he-wang-600.obj", "freedman-he-wang-600.npz")
    curve = np.load("freedman-he-wang-600.npz")["points"]
    print(curve.shape[0])