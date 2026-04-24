from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np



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
# Runtime viewer (PyVista + Qt)
# -----------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Interactive PyVista viewer for curve evolution saved in an .npz file."
    )
    parser.add_argument("npz_path", help="Saved run .npz file.")
    args = parser.parse_args()

    npz_path = Path(args.npz_path).expanduser().resolve()
    payload = load_visualization_npz(npz_path)

    try:
        import pyvista as pv
        from pyvistaqt import QtInteractor
        from PySide6 import QtCore, QtGui, QtWidgets
    except Exception as exc:
        raise SystemExit(
            "This viewer requires pyvista, pyvistaqt, and PySide6.\n"
            "Install them with something like:\n"
            "    pip install pyvista pyvistaqt PySide6\n"
            f"Import error: {exc}"
        )

    traj = payload["traj"]
    grads = payload["grads"]
    closed = payload["closed"]

    n_frames, n_vertices, _ = traj.shape
    first_points = traj[0]
    bbox_min = first_points.min(axis=0)
    bbox_max = first_points.max(axis=0)
    diag = float(np.linalg.norm(bbox_max - bbox_min))
    if diag <= 0.0:
        diag = 1.0

    edge_lengths0 = _edge_lengths(first_points, closed)
    median_edge = float(np.median(edge_lengths0)) if edge_lengths0.size else 1.0

    # Tube radius heuristic: visible but not overly chunky.
    tube_radius = min(max(0.18 * median_edge, 0.004 * diag), 0.02 * diag)

    # Arrow sampling:
    # use all vertices (or every 2nd if extremely dense).
    # Displayed arrow vectors are exactly arrow_multiplier * grads
    # (restricted to the sampled vertices). Arrow thickness and tip size
    # are fixed visualization parameters and do not change with arrow_multiplier.
    if n_vertices <= 1200:
        arrow_step = 1
    else:
        arrow_step = 2

    arrow_indices = np.arange(0, n_vertices, arrow_step, dtype=np.int64)
    if not closed and arrow_indices[-1] != n_vertices - 1:
        arrow_indices = np.unique(np.append(arrow_indices, n_vertices - 1))

    # Fixed arrow appearance parameters in world coordinates.
    arrow_shaft_radius = max(0.18 * tube_radius, 0.0012 * diag)
    arrow_tip_radius = 2.75 * arrow_shaft_radius
    arrow_tip_length = max(4.5 * arrow_shaft_radius, 0.08 * median_edge)

    def scalar_value(key: str, default: Any = "—") -> Any:
        return payload.get(key, default)

    def build_polyline(points: np.ndarray) -> "pv.PolyData":
        points = np.asarray(points, dtype=np.float64)
        if closed:
            pts = np.vstack([points, points[0]])
            n_line = pts.shape[0]
        else:
            pts = points
            n_line = pts.shape[0]

        poly = pv.PolyData()
        poly.points = pts
        poly.lines = np.hstack(([n_line], np.arange(n_line, dtype=np.int64)))
        return poly

    def build_curve_tube(points: np.ndarray, radius: float) -> "pv.PolyData":
        return build_polyline(points).tube(radius=radius, n_sides=18, capping=not closed)

    def build_arrow_mesh(
        points: np.ndarray,
        grad_vectors: np.ndarray,
        arrow_multiplier: float,
    ) -> "pv.PolyData":
        pts = np.asarray(points[arrow_indices], dtype=np.float64)
        vecs = np.asarray(grad_vectors[arrow_indices], dtype=np.float64)

        disp = float(arrow_multiplier) * vecs
        disp_norms = np.linalg.norm(disp, axis=1)
        mask = disp_norms > 1e-14
        if not np.any(mask):
            return pv.PolyData()

        pts = pts[mask]
        disp = disp[mask]
        disp_norms = disp_norms[mask]

        pieces: list[pv.PolyData] = []

        for p, d, length in zip(pts, disp, disp_norms):
            direction = d / length
            local_tip_length = min(arrow_tip_length, 0.8 * length)
            shaft_end = p + d - local_tip_length * direction

            if length > local_tip_length + 1e-14:
                shaft = pv.Line(p, shaft_end).tube(radius=arrow_shaft_radius, n_sides=16, capping=True)
                pieces.append(shaft)

            cone_center = p + d - 0.5 * local_tip_length * direction
            tip = pv.Cone(
                center=cone_center,
                direction=direction,
                height=local_tip_length,
                radius=arrow_tip_radius,
                resolution=20,
                capping=True,
            )
            pieces.append(tip)

        if not pieces:
            return pv.PolyData()

        merged = pieces[0]
        for piece in pieces[1:]:
            merged = merged.merge(piece, merge_points=False)
        return merged

    class CurveEvolutionWindow(QtWidgets.QMainWindow):
        def __init__(self) -> None:
            super().__init__()
            self.setWindowTitle(f"Curve Evolution Viewer — {npz_path.name}")
            self.resize(1600, 950)

            self._frame = 0
            self._initialized_camera = False
            self._play_interval_ms = int(round(1000.0 / 23.0))
            self._arrow_multiplier = 1.0
            self._tube_radius_scale = 1.0
            self._tube_radius = tube_radius

            self.curve_mesh = build_curve_tube(traj[0], self._tube_radius)
            self.arrow_mesh = build_arrow_mesh(traj[0], grads[0], self._arrow_multiplier)

            central = QtWidgets.QWidget()
            self.setCentralWidget(central)
            layout = QtWidgets.QHBoxLayout(central)
            layout.setContentsMargins(8, 8, 8, 8)
            layout.setSpacing(8)

            splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
            layout.addWidget(splitter)

            # Left: VTK viewport
            viewport_container = QtWidgets.QWidget()
            viewport_layout = QtWidgets.QVBoxLayout(viewport_container)
            viewport_layout.setContentsMargins(0, 0, 0, 0)
            viewport_layout.setSpacing(0)
            splitter.addWidget(viewport_container)

            self.plotter = QtInteractor(viewport_container)
            viewport_layout.addWidget(self.plotter.interactor)
            self.plotter.set_background("white")
            self.plotter.enable_anti_aliasing("ssaa")
            self.plotter.camera.SetParallelProjection(False)

            self.curve_actor = self.plotter.add_mesh(
                self.curve_mesh,
                color="#3057D5",
                smooth_shading=True,
                specular=0.25,
                specular_power=18.0,
                ambient=0.12,
                diffuse=0.9,
                show_scalar_bar=False,
                reset_camera=True,
            )
            self.arrow_actor = self.plotter.add_mesh(
                self.arrow_mesh,
                color="#C63A2D",
                smooth_shading=True,
                ambient=0.15,
                diffuse=0.95,
                specular=0.10,
                specular_power=10.0,
                show_scalar_bar=False,
                reset_camera=False,
            )
            self.plotter.reset_camera()
            self._initialized_camera = True

            # Right: controls / metadata
            side_panel = QtWidgets.QWidget()
            side_layout = QtWidgets.QVBoxLayout(side_panel)
            side_layout.setContentsMargins(6, 6, 6, 6)
            side_layout.setSpacing(8)
            splitter.addWidget(side_panel)
            splitter.setStretchFactor(0, 5)
            splitter.setStretchFactor(1, 2)

            header = QtWidgets.QLabel("Curve evolution controls")
            header_font = header.font()
            header_font.setBold(True)
            header_font.setPointSize(header_font.pointSize() + 1)
            header.setFont(header_font)
            side_layout.addWidget(header)

            self.iter_label = QtWidgets.QLabel()
            side_layout.addWidget(self.iter_label)

            self.slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
            self.slider.setMinimum(0)
            self.slider.setMaximum(n_frames - 1)
            self.slider.setSingleStep(1)
            self.slider.setPageStep(max(1, n_frames // 50))
            self.slider.valueChanged.connect(self._set_frame)
            side_layout.addWidget(self.slider)

            frame_row = QtWidgets.QHBoxLayout()
            side_layout.addLayout(frame_row)
            frame_row.addWidget(QtWidgets.QLabel("Frame:"))

            self.frame_edit = QtWidgets.QLineEdit("0")
            self.frame_edit.setValidator(QtGui.QIntValidator(0, n_frames - 1, self))
            self.frame_edit.setMaximumWidth(90)
            self.frame_edit.returnPressed.connect(self._jump_to_frame_from_text)
            frame_row.addWidget(self.frame_edit)

            jump_button = QtWidgets.QPushButton("Go")
            jump_button.clicked.connect(self._jump_to_frame_from_text)
            frame_row.addWidget(jump_button)
            frame_row.addStretch(1)

            arrow_scale_row = QtWidgets.QHBoxLayout()
            side_layout.addLayout(arrow_scale_row)
            arrow_scale_row.addWidget(QtWidgets.QLabel("Arrow multiplier:"))

            self.arrow_scale_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
            self.arrow_scale_slider.setMinimum(1)
            self.arrow_scale_slider.setMaximum(500)
            self.arrow_scale_slider.setSingleStep(1)
            self.arrow_scale_slider.setPageStep(10)
            self.arrow_scale_slider.setValue(100)
            self.arrow_scale_slider.valueChanged.connect(self._arrow_scale_slider_changed)
            arrow_scale_row.addWidget(self.arrow_scale_slider, stretch=1)

            self.arrow_scale_edit = QtWidgets.QLineEdit("1.00")
            self.arrow_scale_edit.setValidator(QtGui.QDoubleValidator(0.01, 1.0e6, 4, self))
            self.arrow_scale_edit.setMaximumWidth(90)
            self.arrow_scale_edit.returnPressed.connect(self._arrow_scale_text_changed)
            arrow_scale_row.addWidget(self.arrow_scale_edit)

            tube_radius_row = QtWidgets.QHBoxLayout()
            side_layout.addLayout(tube_radius_row)
            tube_radius_row.addWidget(QtWidgets.QLabel("Tube thickness:"))

            self.tube_radius_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
            self.tube_radius_slider.setMinimum(1)
            self.tube_radius_slider.setMaximum(500)
            self.tube_radius_slider.setSingleStep(1)
            self.tube_radius_slider.setPageStep(10)
            self.tube_radius_slider.setValue(100)
            self.tube_radius_slider.valueChanged.connect(self._tube_radius_slider_changed)
            tube_radius_row.addWidget(self.tube_radius_slider, stretch=1)

            nav_row = QtWidgets.QHBoxLayout()
            side_layout.addLayout(nav_row)

            self.prev_button = QtWidgets.QPushButton("◀ Prev")
            self.prev_button.clicked.connect(self._prev_frame)
            nav_row.addWidget(self.prev_button)

            self.play_button = QtWidgets.QPushButton("Play")
            self.play_button.setCheckable(True)
            self.play_button.toggled.connect(self._toggle_play)
            nav_row.addWidget(self.play_button)

            self.next_button = QtWidgets.QPushButton("Next ▶")
            self.next_button.clicked.connect(self._next_frame)
            nav_row.addWidget(self.next_button)

            self.export_button = QtWidgets.QPushButton("Export animation")
            self.export_button.clicked.connect(self._export_animation_frames)
            side_layout.addWidget(self.export_button)

            options_group = QtWidgets.QGroupBox("Visualization options")
            options_layout = QtWidgets.QVBoxLayout(options_group)
            options_layout.setContentsMargins(8, 8, 8, 8)
            side_layout.addWidget(options_group)

            self.show_arrows_checkbox = QtWidgets.QCheckBox("Show gradient arrows")
            self.show_arrows_checkbox.setChecked(True)
            self.show_arrows_checkbox.toggled.connect(self._update_actor_visibility)
            options_layout.addWidget(self.show_arrows_checkbox)

            self.fancy_lighting_checkbox = QtWidgets.QCheckBox("Fancy lighting")
            self.fancy_lighting_checkbox.setChecked(True)
            self.fancy_lighting_checkbox.toggled.connect(self._apply_lighting_style)
            options_layout.addWidget(self.fancy_lighting_checkbox)

            info_group = QtWidgets.QGroupBox("Run information")
            info_layout = QtWidgets.QVBoxLayout(info_group)
            info_layout.setContentsMargins(8, 8, 8, 8)
            side_layout.addWidget(info_group, stretch=1)

            self.info_text = QtWidgets.QPlainTextEdit()
            self.info_text.setReadOnly(True)
            self.info_text.setMinimumWidth(300)
            self.info_text.setLineWrapMode(QtWidgets.QPlainTextEdit.LineWrapMode.NoWrap)
            font = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont)
            font.setPointSize(max(8, font.pointSize() - 1))
            self.info_text.setFont(font)
            info_layout.addWidget(self.info_text)

            self.statusBar().showMessage(
                "Mouse controls are enabled in the PyVista viewport: orbit, zoom, pan, etc."
            )

            self.timer = QtCore.QTimer(self)
            self.timer.setInterval(self._play_interval_ms)
            self.timer.timeout.connect(self._play_step)

            self._apply_lighting_style()
            self._set_frame(0)

        def _format_info_text(self) -> str:
            lines = [
                f"file: {npz_path.name}",
                f"frames: {n_frames}",
                f"vertices/frame: {n_vertices}",
                f"curve: {'closed' if closed else 'open'}",
                f"base tube radius: {tube_radius:.6g}",
                f"current tube radius: {self._tube_radius:.6g}",
                f"tube radius scale: {self._tube_radius_scale:.6g}",
                f"arrow count: {len(arrow_indices)}",
                f"arrow multiplier: {self._arrow_multiplier:.6g}",
                f"arrow shaft radius: {arrow_shaft_radius:.6g}",
                f"arrow tip radius: {arrow_tip_radius:.6g}",
                f"arrow nominal tip length: {arrow_tip_length:.6g}",
                "",
                "saved metadata:",
            ]
            for key in KNOWN_METADATA_KEYS:
                if key in payload:
                    lines.append(f"  {key}: {scalar_value(key)}")
            return "\n".join(lines)

        def _refresh_curve_mesh(self) -> None:
            self.curve_mesh.copy_from(build_curve_tube(traj[self._frame], self._tube_radius))
            self._update_info_text()
            self.plotter.render()

        def _refresh_arrow_mesh(self) -> None:
            self.arrow_mesh.copy_from(
                build_arrow_mesh(traj[self._frame], grads[self._frame], self._arrow_multiplier)
            )
            self._update_info_text()
            self._update_actor_visibility()
            self.plotter.render()

        def _update_info_text(self) -> None:
            self.info_text.setPlainText(self._format_info_text())

        def _set_arrow_multiplier(self, value: float) -> None:
            value = max(0.01, float(value))
            self._arrow_multiplier = value

            slider_value = int(round(100.0 * min(value, 5.0)))
            slider_value = max(
                self.arrow_scale_slider.minimum(),
                min(slider_value, self.arrow_scale_slider.maximum()),
            )

            self.arrow_scale_slider.blockSignals(True)
            self.arrow_scale_slider.setValue(slider_value)
            self.arrow_scale_slider.blockSignals(False)

            self.arrow_scale_edit.blockSignals(True)
            self.arrow_scale_edit.setText(f"{value:.2f}")
            self.arrow_scale_edit.blockSignals(False)

            self._refresh_arrow_mesh()

        def _arrow_scale_slider_changed(self, slider_value: int) -> None:
            self._set_arrow_multiplier(slider_value / 100.0)

        def _arrow_scale_text_changed(self) -> None:
            text = self.arrow_scale_edit.text().strip()
            if text == "":
                self.arrow_scale_edit.setText(f"{self._arrow_multiplier:.2f}")
                return
            try:
                value = float(text)
            except ValueError:
                self.arrow_scale_edit.setText(f"{self._arrow_multiplier:.2f}")
                return
            self._set_arrow_multiplier(value)

        def _set_tube_radius_scale(self, value: float) -> None:
            value = max(0.01, float(value))
            self._tube_radius_scale = value
            self._tube_radius = tube_radius * value

            slider_value = int(round(100.0 * min(value, 5.0)))
            slider_value = max(
                self.tube_radius_slider.minimum(),
                min(slider_value, self.tube_radius_slider.maximum()),
            )

            self.tube_radius_slider.blockSignals(True)
            self.tube_radius_slider.setValue(slider_value)
            self.tube_radius_slider.blockSignals(False)

            self._refresh_curve_mesh()

        def _tube_radius_slider_changed(self, slider_value: int) -> None:
            self._set_tube_radius_scale(slider_value / 100.0)

        def _set_frame(self, frame_index: int) -> None:
            frame_index = int(np.clip(frame_index, 0, n_frames - 1))
            self._frame = frame_index

            self.curve_mesh.copy_from(build_curve_tube(traj[frame_index], self._tube_radius))
            self.arrow_mesh.copy_from(build_arrow_mesh(traj[frame_index], grads[frame_index], self._arrow_multiplier))

            self.slider.blockSignals(True)
            self.slider.setValue(frame_index)
            self.slider.blockSignals(False)

            self.frame_edit.blockSignals(True)
            self.frame_edit.setText(str(frame_index))
            self.frame_edit.blockSignals(False)

            self.iter_label.setText(f"Current iterate: {frame_index} / {n_frames - 1}")
            self._update_info_text()
            self._update_actor_visibility()
            self.plotter.render()

        def _jump_to_frame_from_text(self) -> None:
            text = self.frame_edit.text().strip()
            if text == "":
                self.frame_edit.setText(str(self._frame))
                return
            self._set_frame(int(text))

        def _prev_frame(self) -> None:
            self.play_button.setChecked(False)
            self._set_frame(self._frame - 1)

        def _next_frame(self) -> None:
            self.play_button.setChecked(False)
            self._set_frame(self._frame + 1)

        def _toggle_play(self, checked: bool) -> None:
            if checked:
                self.play_button.setText("Stop")
                if self._frame >= n_frames - 1:
                    self._set_frame(0)
                self.timer.start()
            else:
                self.play_button.setText("Play")
                self.timer.stop()

        def _play_step(self) -> None:
            if self._frame >= n_frames - 1:
                self.play_button.setChecked(False)
                return
            self._set_frame(self._frame + 1)

        def _update_actor_visibility(self) -> None:
            self.arrow_actor.SetVisibility(bool(self.show_arrows_checkbox.isChecked()))
            self.plotter.render()

        def _apply_lighting_style(self) -> None:
            fancy = bool(self.fancy_lighting_checkbox.isChecked())
            curve_prop = self.curve_actor.GetProperty()
            arrow_prop = self.arrow_actor.GetProperty()

            if fancy:
                curve_prop.SetAmbient(0.12)
                curve_prop.SetDiffuse(0.92)
                curve_prop.SetSpecular(0.25)
                curve_prop.SetSpecularPower(18.0)
                arrow_prop.SetAmbient(0.10)
                arrow_prop.SetDiffuse(0.95)
                arrow_prop.SetSpecular(0.10)
                arrow_prop.SetSpecularPower(10.0)
            else:
                curve_prop.SetAmbient(0.75)
                curve_prop.SetDiffuse(0.25)
                curve_prop.SetSpecular(0.0)
                curve_prop.SetSpecularPower(1.0)
                arrow_prop.SetAmbient(0.75)
                arrow_prop.SetDiffuse(0.25)
                arrow_prop.SetSpecular(0.0)
                arrow_prop.SetSpecularPower(1.0)

            self.plotter.render()

        def _export_animation_frames(self) -> None:
            export_dir = npz_path.parent / f"{npz_path.stem}__export_frames"
            export_dir.mkdir(parents=True, exist_ok=True)
            width = len(str(n_frames - 1))

            current_camera = self.plotter.camera_position
            current_frame = self._frame
            show_arrows = self.show_arrows_checkbox.isChecked()

            self.play_button.setChecked(False)
            self.setEnabled(False)
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
            try:
                progress = QtWidgets.QProgressDialog(
                    "Exporting PNG frames...",
                    None,
                    0,
                    n_frames,
                    self,
                )
                progress.setWindowTitle("Export animation")
                progress.setMinimumDuration(0)
                progress.setValue(0)
                progress.show()

                for k in range(n_frames):
                    self._set_frame(k)
                    self.plotter.camera_position = current_camera
                    self.arrow_actor.SetVisibility(bool(show_arrows))
                    self.plotter.render()

                    out_path = export_dir / f"{npz_path.stem}_{k:0{width}d}.png"
                    self.plotter.screenshot(str(out_path))
                    progress.setValue(k + 1)
                    QtWidgets.QApplication.processEvents()

                progress.close()
            finally:
                self._set_frame(current_frame)
                self.plotter.camera_position = current_camera
                self.arrow_actor.SetVisibility(bool(show_arrows))
                self.plotter.render()
                QtWidgets.QApplication.restoreOverrideCursor()
                self.setEnabled(True)

            QtWidgets.QMessageBox.information(
                self,
                "Export complete",
                f"Saved {n_frames} PNG frames to:\n{export_dir}",
            )

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = CurveEvolutionWindow()
    window.show()
    app.exec()


if __name__ == "__main__":
    main()
