"""
Online planning demos in the MuJoCo viewer.

    repcurve-mujoco knot
    repcurve-mujoco line            # drag the red obstacle: double-click, then Ctrl + right-drag
    repcurve-mujoco line --move     # the ball sweeps by itself

MuJoCo is used for geometry and display only (mj_forward, no dynamics).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from xml.sax.saxutils import quoteattr

import numpy as np
import mujoco as mj
import mujoco.viewer
from repulsive_curves.curve import Curve
from repulsive_curves.repulsors import KnotRepulsor, LineRepulsor
from repulsive_curves.utils.warp_utils import wp_geom_mesh_from_mj

HEIGHT = 0.4
RED = 'rgba="0.9 0.2 0.2 0.7" contype="0" conaffinity="0"'
# --obstacle -> (asset XML, geom XML)

OBSTACLE_CAD = "objects/mj_mug.obj"
OBSTACLE_NAME = "obstacle"
PRIMITIVE_OBSTACLES = {
    "sphere": ('<mesh name="ball" builtin="sphere" params="3" scale="0.1 0.1 0.1"/>', 'type="mesh" mesh="ball"'),
    "box": ('<mesh name="cube" builtin="box" params="2 2 2 0.16 0.16 0.16"/>', 'type="mesh" mesh="cube"'),
}


def obstacle_xml(kind, size, euler):
    """(asset XML, geom XML) for a preset name or a mesh file (.obj / .stl)."""
    if kind in PRIMITIVE_OBSTACLES:
        return PRIMITIVE_OBSTACLES[kind]
    path = Path(kind).expanduser().resolve()
    if not path.is_file():
        raise SystemExit(f"--obstacle_type: not a preset {list(PRIMITIVE_OBSTACLES)} or an existing file: {kind}")
    attrs = f"file={quoteattr(str(path))} inertia=\"shell\""
    if size > 0:  # rescale so the longest side is `size` metres
        probe = mujoco.MjModel.from_xml_string(
            f'<mujoco><asset><mesh name="m" {attrs}/></asset>'
            f'<worldbody><geom type="mesh" mesh="m"/></worldbody></mujoco>')
        scale = size / np.ptp(probe.mesh_vert, axis=0).max()  # axes are MuJoCo's principal axes
        attrs += f' scale="{scale} {scale} {scale}"'
    return (f'<mesh name="obj" {attrs}/>',
            f'type="mesh" mesh="obj" euler="{euler[0]} {euler[1]} {euler[2]}"')


def trefoil(n=72, scale=0.12) -> np.ndarray:
    """A lopsided, flattened trefoil so there is something to optimize."""
    t = np.linspace(0, 2 * np.pi, 2000)
    x = np.sin(t) + 2 * np.sin(2 * t)
    y = (np.cos(t) - 2 * np.cos(2 * t)) * 0.6
    z = -np.sin(3 * t) * 0.45
    P = scale * np.column_stack((x, y, z)) + [0, 0, HEIGHT]
    # resample to equal edge lengths (the flow keeps whatever lengths it starts with)
    arc = np.concatenate(([0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))))
    u = np.linspace(0, arc[-1], n, endpoint=False)
    return np.column_stack([np.interp(u, arc, P[:, d]) for d in range(3)])


def build_model(curve, tube, obstacle=None):
    """One mocap body with a capsule geom per curve edge, plus an optional (position, kind) obstacle."""
    bodies, asset = [], ""
    for k in range(len(curve.connectivity.edges)):
        r, g, b = 0.5 + 0.5 * np.cos(2 * np.pi * (k / curve.n + np.array([0, 1 / 3, 2 / 3])))
        bodies.append(
            f'<body name="seg{k}" mocap="true"><geom name="seg{k}" type="capsule" '
            f'size="{tube} 0.01" rgba="{r:.3f} {g:.3f} {b:.3f} 1" contype="0" conaffinity="0"/></body>')
    if obstacle is not None:
        pos, (asset, geom) = obstacle
        bodies.append(
            f'<body name="{OBSTACLE_NAME}" mocap="true" pos="{pos[0]} {pos[1]} {pos[2]}">'
            f'<geom name="{OBSTACLE_NAME}" {geom} {RED}/></body>')
    xml = f"""
    <mujoco>
      <statistic center="0 0 {HEIGHT}" extent="0.9"/>
      <visual><headlight ambient="0.4 0.4 0.4"/><global offwidth="960" offheight="720"/></visual>
      <asset>{asset}</asset>
      <worldbody>
        <light pos="0 -1 2" dir="0 0.5 -1"/>
        <geom type="plane" size="2 2 0.1" rgba="0.25 0.28 0.32 1"/>
        {''.join(bodies)}
      </worldbody>
    </mujoco>"""
    model = mj.MjModel.from_xml_string(xml)
    return model, mj.MjData(model)


def geom_world_bounds(model, data, geom_name) -> tuple[float, float]:
    """Lower and upper corner of a geom in the world frame."""
    g = model.geom(geom_name)
    gid = g.id
    if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH:
        mid = model.geom_dataid[gid]
        first = model.mesh_vertadr[mid]
        local = model.mesh_vert[first:first + model.mesh_vertnum[mid]]
    else:
        center, half = model.geom_aabb[gid, :3], model.geom_aabb[gid, 3:]
        local = center + half * np.array(np.meshgrid(*[[-1, 1]] * 3)).reshape(3, -1).T
    world = data.geom_xpos[gid] + local @ data.geom_xmat[gid].reshape(3, 3).T
    return world.min(axis=0), world.max(axis=0)


def geom_warn_if_open(mesh):
    """The inside/outside test needs every edge to be shared by an even number of triangles."""
    points, faces = mesh.points.numpy(), mesh.indices.numpy().reshape(-1, 3)
    _, weld = np.unique(points.round(6), axis=0, return_inverse=True)  # merge duplicated vertices
    faces = weld.reshape(-1)[faces]
    edges = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    _, count = np.unique(edges, axis=0, return_counts=True)
    if (count % 2).any():
        print(f"WARNING: mesh is not watertight ({(count % 2).sum()} open edges); "
              "inside/outside signs may be wrong")


# low -> high energy: blue, cyan, green, yellow, red
COLOR_STOPS = np.array([[0.10, 0.25, 0.90], [0.00, 0.80, 0.90], [0.20, 0.85, 0.20],
                        [1.00, 0.85, 0.00], [0.90, 0.05, 0.05]])


def energy_colors(energy, color_max=None) -> np.ndarray:
    """
    RGB per edge. By default the scale is relative to the current frame (lowest
    edge blue, highest red). With color_max it is fixed: 0 blue, >= color_max red.
    """
    if color_max is None:
        low, span = energy.min(), max(np.ptp(energy), 1e-7)  # floor: all blue when ~zero
    else:
        low, span = 0.0, color_max
    t = np.sqrt(np.clip((energy - low) / span, 0, 1))  # sqrt keeps small values visible
    x = np.linspace(0, 1, len(COLOR_STOPS))
    return np.column_stack([np.interp(t, x, COLOR_STOPS[:, c]) for c in range(3)])


def draw_curve(model, data, planner, color_max=None):
    """Place every capsule on its edge and color it by that edge's energy."""
    curve = planner.curve
    P = curve.points
    colors = energy_colors(planner.edge_energy, color_max)
    for k, (i, j) in enumerate(curve.connectivity.edges):
        e = P[j] - P[i]
        length = np.linalg.norm(e)
        mid = model.body(f"seg{k}").mocapid[0]
        data.mocap_pos[mid] = 0.5 * (P[i] + P[j])
        quat = np.empty(4)
        mj.mju_quatZ2Vec(quat, e / length)
        data.mocap_quat[mid] = quat
        gid = model.geom(f"seg{k}").id
        model.geom_size[gid, 1] = 0.5 * length
        model.geom_rbound[gid] = 0.5 * length + model.geom_size[gid, 0]
        model.geom_rgba[gid, :3] = colors[k]
    mj.mj_forward(model, data)


def make_scene(name, move, obstacle_type=OBSTACLE_CAD,
               size=0.2, euler=(0, 0, 0),
               device="cuda", color_max=None):
    """Returns (planner, model, data, tick) where tick(t, iters) advances one frame."""
    if name == "knot":
        planner = KnotRepulsor(trefoil())
        model, data = build_model(planner.curve, tube=0.014)

        def tick(t, iters):
            for _ in range(iters):
                if not planner.iterate():
                    break
            return f"E={planner.value:.2f}  |g|={planner.grad_norm:.3f}  min edge dist={planner.min_distance():.3f}"
    else:
        obstacle_pos = np.array([0, 0, HEIGHT])
        start, end, tube = (-0.5, 0.0, HEIGHT), (0.5, 0.0, HEIGHT), 0.012
        # the MuJoCo geom must exist (and be posed) before it can be converted
        line = Curve(np.linspace(start, end, 41), closed=False)

        # Scene Model
        model, data = build_model(line, tube, obstacle=((0, 0, 0), obstacle_xml(obstacle_type, size, euler)))
        mujoco.mj_forward(model, data)
        obst_mocap_id = model.body(OBSTACLE_NAME).mocapid[0]

        # A CAD's origin can be anywhere, so place the obstacle by its bounding box.
        low, high = geom_world_bounds(model, data, OBSTACLE_NAME)
        offset = -0.5 * (low + high)  # body position that centres it on the world origin
        near = 0.5 * (high - low)[1]

        # Touching, not overlapping: a line that starts through a thin wall can stay stuck in it
        center = np.array([0.0, -0.3 if move else -near - tube, HEIGHT - 0.02])
        data.mocap_pos[obst_mocap_id] = center + offset
        mj.mj_forward(model, data)

        # Obstacle mesh
        obst_mesh = wp_geom_mesh_from_mj(model, data, OBSTACLE_NAME, device)
        geom_warn_if_open(obst_mesh)

        # Line planner with obstacle mesh
        planner = LineRepulsor(obst_mesh, n=line.n, start=start, end=end, tube=tube)
        obst_geom_id = model.geom(OBSTACLE_NAME).id
        x0, R0 = data.geom_xpos[obst_geom_id].copy(), data.geom_xmat[obst_geom_id].reshape(3, 3).copy()

        def tick(t, iters):
            if move:
                data.mocap_pos[obst_mocap_id] = [0.15 * np.sin(0.3 * t), -0.3 * np.cos(0.8 * t), HEIGHT - 0.02]
            mj.mj_kinematics(model, data)  # apply dragging / animation to geom_xpos
            R = data.geom_xmat[obst_geom_id].reshape(3, 3) @ R0.T  # motion since the mesh was built
            planner.set_obstacle_pose(R, data.geom_xpos[obst_geom_id] - R @ x0)
            for _ in range(iters):
                if not planner.iterate():
                    break
            return f"E={planner.value:.5f}  |g|={planner.grad_norm:.2e}  clearance={planner.clearance:+.4f}"

    draw_curve(model, data, planner, color_max)
    return planner, model, data, tick


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene", nargs="?", default="line", choices=["knot", "line"])
    ap.add_argument("--iters", type=int, help="optimizer iterations per frame (default: knot 1, line 4)")
    ap.add_argument("--move", action="store_true", help="line: animate the obstacle")
    ap.add_argument("--headless", type=int, metavar="FRAMES", help="run without a window and print metrics")
    ap.add_argument("--obstacle_type", choices=PRIMITIVE_OBSTACLES, default=OBSTACLE_CAD,
                    help="line: MuJoCo geom to convert")
    ap.add_argument("--color-max", type=float,
                    help="edge energy shown as red (default: rescale to each frame's range)")
    ap.add_argument("--device", default="cuda", help="line: Warp device, e.g. cpu or cuda:0")
    args = ap.parse_args()
    iters = args.iters or (1 if args.scene == "knot" else 4)
    planner, model, data, tick = make_scene(args.scene, args.move, args.obstacle_type,
                                            device=args.device, color_max=args.color_max)
    color_max = args.color_max

    if args.headless:
        t0 = time.perf_counter()
        for f in range(args.headless):
            status = tick(f / 60, iters)
            draw_curve(model, data, planner, color_max)
            if f % max(args.headless // 10, 1) == 0 or f == args.headless - 1:
                print(f"frame {f:4d}  {status}")
        print(f"{1000 * (time.perf_counter() - t0) / args.headless:.1f} ms/frame")
        return

    initial = planner.curve.points.copy()
    ui = {"paused": False, "reset": False}

    def on_key(key):
        if key == ord(" "):
            ui["paused"] = not ui["paused"]
        elif key == 259:  # Backspace
            ui["reset"] = True

    with mj.viewer.launch_passive(model, data, key_callback=on_key) as viewer:
        print("Space: pause/resume   Backspace: reset curve")
        t, frame = 0.0, 0
        while viewer.is_running():
            start = time.perf_counter()
            with viewer.lock():
                if ui["reset"]:
                    planner.curve.points = initial
                    planner.tau, ui["reset"] = 0.01, False
                # move the dragged mocap body (the passive viewer leaves this to the caller)
                mj.mjv_applyPerturbPose(model, data, viewer.perturb, 0)
                status = None
                if not ui["paused"]:
                    status = tick(t, iters)
                    t += 1 / 60
                draw_curve(model, data, planner, color_max)
            viewer.sync()
            frame += 1
            if status and frame % 60 == 0:
                print(status)
            time.sleep(max(0.0, 1 / 60 - (time.perf_counter() - start)))


if __name__ == "__main__":
    main()
