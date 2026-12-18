from __future__ import annotations

import argparse
import queue
import struct
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import repulsive_curves


def _np_scalar_to_python(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        if value.shape == ():
            return value.item()
        return value
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            return value
    return value


KNOWN_METADATA_KEYS = [
    "kernel_name",
    "preconditioner_name",
    "coulomb_alpha",
    "tpe_alpha",
    "tpe_beta",
    "max_iters",
    "stop_tol",
    "constraint_tol",
    "armijo_alpha",
    "backtrack_beta",
    "max_backtracks",
    "max_newton_iters",
]


def load_visualization_npz(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        payload: dict[str, Any] = {k: _np_scalar_to_python(data[k]) for k in data.files}

    if "traj" not in payload:
        raise ValueError(f"{path} does not contain 'traj'.")
    if "grads" not in payload:
        raise ValueError(f"{path} does not contain 'grads'.")
    if "closed" not in payload:
        raise ValueError(f"{path} does not contain 'closed'.")

    traj = np.asarray(payload["traj"], dtype=np.float64)
    grads = np.asarray(payload["grads"], dtype=np.float64)
    closed = bool(payload["closed"])

    if traj.ndim != 3 or traj.shape[-1] != 3:
        raise ValueError(f"traj must have shape (n_frames, n_vertices, 3); got {traj.shape}.")
    if grads.shape != traj.shape:
        raise ValueError(f"grads must have the same shape as traj; got {grads.shape} vs {traj.shape}.")
    if traj.shape[0] < 1:
        raise ValueError("traj must contain at least one frame.")
    if traj.shape[1] < 2:
        raise ValueError("Each frame must contain at least two vertices.")

    payload["traj"] = traj
    payload["grads"] = grads
    payload["closed"] = closed
    return payload


def _edge_lengths(points: np.ndarray, closed: bool) -> np.ndarray:
    if closed:
        diff = np.roll(points, -1, axis=0) - points
    else:
        diff = np.diff(points, axis=0)
    return np.linalg.norm(diff, axis=1)


# -----------------------------
# Runtime viewer (MuJoCo)
# -----------------------------
try:
    import mujoco as mj
    import mujoco.viewer
except Exception as exc:
    raise SystemExit(
        "This viewer requires MuJoCo.\n"
        "Install it with:  uv pip install mujoco\n"
        f"Import error: {exc}"
    )

PLAY_FPS = 23.0
EXPORT_SIZE = (1600, 960)  # width, height
CURVE_RGBA = np.array([0x30, 0x57, 0xD5, 255], dtype=np.float32) / 255
ARROW_RGBA = np.array([0xC6, 0x3A, 0x2D, 255], dtype=np.float32) / 255

# GLFW key codes
KEY_SPACE, KEY_ENTER, KEY_RIGHT, KEY_LEFT = 32, 257, 262, 263
KEY_PAGE_UP, KEY_PAGE_DOWN, KEY_HOME, KEY_END = 266, 267, 268, 269


def write_png(path: Path, rgb: np.ndarray) -> None:
    """Minimal PNG writer, so that export needs no imaging library."""
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 6))
        + chunk(b"IEND", b"")
    )


class CurveEvolution:
    """Holds the run data and the UI state, and draws them into any MuJoCo scene."""

    def __init__(self, npz_path: Path, arrow_multiplier: float = 1.0) -> None:
        self.npz_path = npz_path
        self.payload = load_visualization_npz(npz_path)
        self.traj = self.payload["traj"]
        self.grads = self.payload["grads"]
        self.closed = self.payload["closed"]
        self.n_frames, self.n_vertices, _ = self.traj.shape

        first = self.traj[0]
        diag = float(np.linalg.norm(np.ptp(first, axis=0))) or 1.0
        lengths = _edge_lengths(first, self.closed)
        median_edge = float(np.median(lengths)) if lengths.size else 1.0

        # Tube radius heuristic: visible but not overly chunky.
        self.tube_radius = min(max(0.18 * median_edge, 0.004 * diag), 0.02 * diag)
        self.arrow_radius = max(0.18 * self.tube_radius, 0.0012 * diag)

        step = 1 if self.n_vertices <= 1200 else 2
        self.arrow_indices = np.arange(0, self.n_vertices, step)
        if not self.closed and self.arrow_indices[-1] != self.n_vertices - 1:
            self.arrow_indices = np.append(self.arrow_indices, self.n_vertices - 1)

        # Framing covers every frame, so the curve never leaves the view.
        low, high = self.traj.min(axis=(0, 1)), self.traj.max(axis=(0, 1))
        self.center = 0.5 * (low + high)
        self.extent = 0.5 * float(np.linalg.norm(high - low)) or 1.0

        # name -> (min, max, initial). Each becomes a slider in the "Control" panel.
        self.controls = {
            "frame": (0, max(self.n_frames - 1, 1), 0),
            "play": (0, 1, 0),
            "show_arrows": (0, 1, 1),
            "arrow_multiplier": (0.01, max(5.0, arrow_multiplier), arrow_multiplier),
            "tube_thickness": (0.01, 5.0, 1.0),
            "fancy_lighting": (0, 1, 1),
        }
        self.values = {name: float(c[2]) for name, c in self.controls.items()}

    # ---- state ----
    @property
    def frame(self) -> int:
        return int(np.clip(round(self.values["frame"]), 0, self.n_frames - 1))

    def set(self, name: str, value: float) -> None:
        low, high, _ = self.controls[name]
        self.values[name] = float(np.clip(value, low, high))

    # ---- MuJoCo ----
    def build_model(self) -> mj.MjModel:
        """
        The model holds no curve geometry. Its dummy actuators exist only to
        give the viewer native sliders; physics is never stepped.
        """
        joints = "".join(
            f'<body name="b_{n}"><joint name="j_{n}" type="slide"/>'
            f'<inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/></body>'
            for n in self.controls
        )
        motors = "".join(
            f'<motor name="{n}" joint="j_{n}" ctrllimited="true" ctrlrange="{lo} {hi}"/>'
            for n, (lo, hi, _) in self.controls.items()
        )
        c = " ".join(map(str, self.center))
        return mj.MjModel.from_xml_string(f"""
        <mujoco>
          <statistic center="{c}" extent="{self.extent}"/>
          <visual>
            <headlight ambient="0.25 0.25 0.25" diffuse="0.6 0.6 0.6" specular="0.3 0.3 0.3"/>
            <global offwidth="{EXPORT_SIZE[0]}" offheight="{EXPORT_SIZE[1]}"/>
            <quality offsamples="8"/>
          </visual>
          <asset>
            <texture type="skybox" builtin="flat" rgb1="1 1 1" rgb2="1 1 1" width="64" height="64"/>
          </asset>
          <worldbody>{joints}</worldbody>
          <actuator>{motors}</actuator>
        </mujoco>""")

    def set_camera(self, cam: mj.MjvCamera) -> None:
        """Top view of the x-y plane."""
        cam.type = mj.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = self.center
        cam.distance = 2.6 * self.extent
        cam.azimuth, cam.elevation = 90.0, -90.0

    def draw(self, scene: mj.MjvScene, first_geom: int = 0) -> None:
        """Write the current frame's tube and arrows into scene.geoms[first_geom:]."""
        points = self.traj[self.frame]
        fancy = self.values["fancy_lighting"] >= 0.5
        n = first_geom

        def add(kind, radius, start, end, rgba):
            nonlocal n
            if n >= scene.maxgeom or np.linalg.norm(end - start) <= 1e-14:
                return
            geom = scene.geoms[n]
            mj.mjv_initGeom(geom, kind, np.zeros(3), np.zeros(3), np.eye(3).ravel(), rgba)
            mj.mjv_connector(geom, kind, radius, start, end)
            geom.category = mj.mjtCatBit.mjCAT_DECOR
            geom.specular = 0.3 if fancy else 0.0
            geom.shininess = 0.5 if fancy else 0.0
            geom.emission = 0.0 if fancy else 0.6
            n += 1

        radius = self.tube_radius * self.values["tube_thickness"]
        ends = np.roll(points, -1, axis=0) if self.closed else points[1:]
        for start, end in zip(points, ends):
            add(mj.mjtGeom.mjGEOM_CAPSULE, radius, start, end, CURVE_RGBA)

        if self.values["show_arrows"] >= 0.5:
            vectors = self.values["arrow_multiplier"] * self.grads[self.frame]
            for i in self.arrow_indices:
                add(mj.mjtGeom.mjGEOM_ARROW, self.arrow_radius,
                    points[i], points[i] + vectors[i], ARROW_RGBA)
        scene.ngeom = n

    # ---- overlay ----
    def info_text(self) -> tuple[str, str]:
        rows = [
            ("iterate", f"{self.frame} / {self.n_frames - 1}"),
            ("state", "playing" if self.values["play"] >= 0.5 else "stopped"),
            ("file", self.npz_path.name),
            ("vertices/frame", self.n_vertices),
            ("curve", "closed" if self.closed else "open"),
            ("tube radius", f"{self.tube_radius * self.values['tube_thickness']:.4g}"),
            ("arrow multiplier", f"{self.values['arrow_multiplier']:.3g}"),
            ("arrow count", len(self.arrow_indices)),
        ]
        rows += [(k, self.payload[k]) for k in KNOWN_METADATA_KEYS if k in self.payload]
        return "\n".join(str(k) for k, _ in rows), "\n".join(str(v) for _, v in rows)

    # ---- export ----
    def export(self, out_dir: Path, cam: mj.MjvCamera, progress=None) -> None:
        """Render every frame to PNG with the given camera."""
        out_dir.mkdir(parents=True, exist_ok=True)
        model = self.build_model()
        data = mj.MjData(model)
        mj.mj_forward(model, data)
        width, height = EXPORT_SIZE
        digits = len(str(self.n_frames - 1))
        saved = self.values["frame"]
        try:
            with mj.Renderer(model, height, width) as renderer:
                for k in range(self.n_frames):
                    self.values["frame"] = k
                    renderer.update_scene(data, camera=cam)
                    self.draw(renderer.scene, first_geom=renderer.scene.ngeom)
                    write_png(out_dir / f"{self.npz_path.stem}_{k:0{digits}d}.png", renderer.render())
                    if progress:
                        progress(k + 1, self.n_frames)
        finally:
            self.values["frame"] = saved

    # ---- interactive loop ----
    def run(self) -> None:
        model = self.build_model()
        data = mj.MjData(model)
        ids = {name: model.actuator(name).id for name in self.controls}
        for name, i in ids.items():
            data.ctrl[i] = self.values[name]
        mj.mj_forward(model, data)

        keys: queue.SimpleQueue[int] = queue.SimpleQueue()  # callback runs on the viewer thread
        export_dir = self.npz_path.parent / f"{self.npz_path.stem}__export_frames"
        status = ""

        def handle_key(key: int) -> bool:
            """Apply one key press. Returns True if an export was requested."""
            page = max(1, self.n_frames // 50)
            jumps = {KEY_LEFT: -1, KEY_RIGHT: 1, KEY_PAGE_UP: -page, KEY_PAGE_DOWN: page,
                     KEY_HOME: -self.n_frames, KEY_END: self.n_frames}
            if key == KEY_SPACE:
                playing = self.values["play"] >= 0.5
                if not playing and self.frame >= self.n_frames - 1:
                    self.set("frame", 0)
                self.set("play", 0 if playing else 1)
            elif key in jumps:
                self.set("play", 0)
                self.set("frame", self.frame + jumps[key])
            return key == KEY_ENTER

        with mj.viewer.launch_passive(model, data, key_callback=keys.put, show_left_ui=False) as viewer:
            with viewer.lock():
                self.set_camera(viewer.cam)
            next_step = time.perf_counter()

            while viewer.is_running():
                export_requested = False
                with viewer.lock():
                    # sliders moved by the user
                    for name, i in ids.items():
                        if data.ctrl[i] != self.values[name]:
                            self.set(name, data.ctrl[i])
                    while not keys.empty():
                        export_requested |= handle_key(keys.get())

                    now = time.perf_counter()
                    if self.values["play"] < 0.5:
                        next_step = now + 1.0 / PLAY_FPS
                    elif now >= next_step:
                        next_step = max(next_step + 1.0 / PLAY_FPS, now)
                        if self.frame >= self.n_frames - 1:
                            self.set("play", 0)
                        else:
                            self.set("frame", self.frame + 1)

                    self.set("frame", self.frame)  # snap the slider to whole iterates
                    for name, i in ids.items():
                        data.ctrl[i] = self.values[name]
                    self.draw(viewer.user_scn)
                    cam = mj.MjvCamera()
                    cam.type = mj.mjtCamera.mjCAMERA_FREE
                    cam.lookat[:] = viewer.cam.lookat
                    cam.distance = viewer.cam.distance
                    cam.azimuth, cam.elevation = viewer.cam.azimuth, viewer.cam.elevation

                labels, values = self.info_text()
                help_keys = "Space\nLeft/Right\nPgUp/PgDn\nHome/End\nEnter\nsliders"
                help_text = ("play / stop\nprevious / next\njump back / forward\nfirst / last\n"
                             "export PNG frames\nright panel > Control")
                texts = [
                    (mj.mjtFontScale.mjFONTSCALE_150, mj.mjtGridPos.mjGRID_TOPLEFT, labels, values),
                    (mj.mjtFontScale.mjFONTSCALE_150, mj.mjtGridPos.mjGRID_BOTTOMLEFT,
                     help_keys + ("\n" + status if status else ""), help_text),
                ]
                viewer.set_texts(texts)
                viewer.sync()

                if export_requested:
                    self.set("play", 0)

                    def progress(k, total):
                        if k == total or k % 10 == 0:
                            viewer.set_texts((None, mj.mjtGridPos.mjGRID_TOP,
                                              f"Exporting {k} / {total}", ""))
                            viewer.sync()

                    try:
                        self.export(export_dir, cam, progress)
                        status = f"saved to {export_dir.name}"
                    except Exception as exc:  # keep the viewer open
                        status = "export failed (see terminal)"
                        print(f"Export failed: {exc}")
                    else:
                        print(f"Saved {self.n_frames} PNG frames to {export_dir}")

                time.sleep(1.0 / 120.0)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Interactive MuJoCo viewer for curve evolution saved in an .npz file."
    )
    npz_file = str(Path(
        repulsive_curves.__file__).resolve().parent.parent.parent / "outputs" / "test_open_curve_tpe_H1.npz")
    parser.add_argument("npz_path", nargs="?", default=npz_file, help="Saved run .npz file.")
    parser.add_argument("--frame", type=int, default=0, help="Iterate to start at.")
    parser.add_argument("--arrow-multiplier", type=float, default=1.0, help="Initial gradient arrow scale.")
    parser.add_argument("--export", metavar="DIR", help="Render all frames to PNG in DIR without a window.")
    args = parser.parse_args()

    app = CurveEvolution(Path(args.npz_path).expanduser().resolve(), max(0.01, args.arrow_multiplier))
    app.set("frame", args.frame)

    if args.export:
        cam = mj.MjvCamera()
        app.set_camera(cam)
        app.export(Path(args.export), cam)
        print(f"Saved {app.n_frames} PNG frames to {args.export}")
    else:
        app.run()


if __name__ == "__main__":
    main()
