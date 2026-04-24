"""
Command-line app for running projected gradient descent on an .obj curve.

This module defines the `repcurve-flow` command. It loads a polygonal curve
from an .obj file, constructs the selected repulsive energy and preconditioner,
runs the projected gradient flow, and saves the resulting data to
an .npz file in the current working directory's `outputs/` folder.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.sparse import csc_matrix

from repulsive_curves.curve import Curve
from repulsive_curves.energies import CoulombKernel, Energy, TangentPointKernel
from repulsive_curves.gradient_descent import GradientFlow, Stepper 

def _build_preconditioner_matrix(curve: Curve, preconditioner_name: str) -> "csc_matrix":

    preconditioner_name = preconditioner_name.strip()
    if preconditioner_name == "H1":
        return curve.matrices.vector_stiffness_matrix()
    if preconditioner_name == "L2":
        return curve.matrices.vector_mass_matrix()
    if preconditioner_name == "none":
        return curve.matrices.raw_gradient_matrix()

    raise ValueError(f"Unknown preconditioner {preconditioner_name!r}. Expected one of H1, L2, none.")


def _build_energy(
    kernel_name: str,
    *,
    device: str,
    coulomb_alpha: float,
    tpe_alpha: float,
    tpe_beta: float,
) -> tuple[Energy, str]:
    
    kernel_name = kernel_name.strip().lower()

    if kernel_name == "coulomb":
        return ( 
            Energy(
                kernel=CoulombKernel(alpha=coulomb_alpha),
                device=device
            ),
            "coulomb"
        )

    if kernel_name == "tpe":
        return (
            Energy(
                kernel=TangentPointKernel(alpha=tpe_alpha, beta=tpe_beta),
                device=device
            ),
            "tpe"
        )

    raise ValueError(
        f"Unknown energy {kernel_name!r}. Expected 'coulomb' or 'tpe'."
    )


def _npz_output_path(input_obj_filename: str | Path, preconditioner_name: str, kernel_name: str) -> Path:
    out_dir = Path.cwd() / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    input_path = Path(input_obj_filename)
    return out_dir / f"{input_path.stem}_{kernel_name}_{preconditioner_name}.npz"


def save_gradient_flow_run(
    output_path: str | Path,
    *,
    traj: np.ndarray,
    energies: np.ndarray,
    grads: np.ndarray,
    step_durations: np.ndarray,
    preconditioner_name: str,
    kernel_name: str,
    coulomb_alpha: float,
    tpe_alpha: float,
    tpe_beta: float,
    closed: bool,
    max_iters: int,
    stop_tol: float,
    constraint_tol: float,
    armijo_alpha: float,
    backtrack_beta: float,
    max_backtracks: int,
    max_newton_iters: int,
    device: str,
    converged: bool,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        output_path,
        traj=np.asarray(traj, dtype=np.float64),
        energies=np.asarray(energies, dtype=np.float64),
        grads=np.asarray(grads, dtype=np.float64),
        step_durations=np.asarray(step_durations, dtype=np.float64),
        preconditioner_name=np.str_(preconditioner_name),
        kernel_name=np.str_(kernel_name),
        coulomb_alpha=np.float64(coulomb_alpha),
        tpe_alpha=np.float64(tpe_alpha),
        tpe_beta=np.float64(tpe_beta),
        closed=np.bool_(closed),
        max_iters=np.int64(max_iters),
        stop_tol=np.float64(stop_tol),
        constraint_tol=np.float64(constraint_tol),
        armijo_alpha=np.float64(armijo_alpha),
        backtrack_beta=np.float64(backtrack_beta),
        max_backtracks=np.int64(max_backtracks),
        max_newton_iters=np.int64(max_newton_iters),
        device=np.str_(device),
        converged=np.bool_(converged)
    )


def save_obj_frames(
    *,
    traj: np.ndarray,
    closed: bool,
    saved_npz_path: str | Path,
) -> None:
    """
    Save each iterate as a separate .obj curve file.

    The .obj files are written next to the saved .npz file. If the saved .npz is

        outputs/knot_tpe_H1.npz

    then the iterate files are named like

        outputs/knot_tpe_H1_000.obj
        outputs/knot_tpe_H1_001.obj
        ...

    with enough zero-padding to represent the final iterate index.

    Parameters
    ----------
    traj:
        Curve trajectory with shape `(n_frames, n_vertices, 3)`.
    closed:
        Whether each frame should be saved as a closed polygonal curve.
    saved_npz_path:
        Path to the corresponding saved .npz file. Its parent directory and stem
        determine where the .obj frames are written and how they are named.
    """
    output_dir = Path(saved_npz_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    saved_npz_path = Path(saved_npz_path)
    stem = saved_npz_path.stem

    n_frames = int(traj.shape[0])
    width = len(str(n_frames - 1))

    for k, points in enumerate(traj):
        obj_path = output_dir / f"{stem}_{k:0{width}d}.obj"
        Curve(points, closed=closed).to_obj(obj_path)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run projected gradient descent on a curve loaded from an .obj file, and save the result to an .npz file."
    )

    parser.add_argument("input_path", help="Input .obj file (curve).")

    parser.add_argument(
        "--save-obj-frames",
        action="store_true",
        help="Also save each iterate as a separate .obj file (will save in outputs/ folder).",
    )

    parser.add_argument("--preconditioner", default="H1", choices=["H1", "L2", "none"], help="Inner product / preconditioner choice.")
    parser.add_argument("--energy", default="tpe", choices=["coulomb", "tpe"], help="Energy / kernel choice.")
    parser.add_argument("--coulomb-alpha", type=float, default=2.0, help="Alpha parameter for the Coulomb kernel.")
    parser.add_argument("--tpe-alpha", type=float, default=2.0, help="Alpha parameter for the tangent-point kernel.")
    parser.add_argument("--tpe-beta", type=float, default=4.5, help="Beta parameter for the tangent-point kernel.")

    parser.add_argument("--iters", type=int, default=100, help="Maximum number of outer iterations.")
    parser.add_argument("--stop-tol", type=float, default=1e-4, help="Gradient flow stopping tolerance (L2 norm of projected gradient).")
    parser.add_argument("--constraint-tol", type=float, default=1e-6, help="Constraint projection tolerance (if you are not sure what this is, do not use).")
    parser.add_argument("--armijo-alpha", type=float, default=1e-4, help="Armijo line-search parameter for backtracking line search (if you are not sure what this is, do not use).")
    parser.add_argument("--backtrack-beta", type=float, default=0.5, help="Backtracking reduction factor for backtracking line search (if you are not sure what this is, do not use).")
    parser.add_argument("--max-backtracks", type=int, default=100, help="Maximum number of backtracking reductions (if you are not sure what this is, do not use).")
    parser.add_argument("--max-newton-iters", type=int, default=10, help="Maximum number of Newton projection iterations during constraint projection (if you are not sure what this is, do not use).")

    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="Torch device string, e.g. cpu or cuda.")
    parser.add_argument("--verbose", action="store_true", help="Print per-iterate information.")

    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    input_path = Path(args.input_path).expanduser().resolve()

    if input_path.suffix.lower() != ".obj":
        raise ValueError(f"Expected an .obj input file, but got {input_path.suffix!r}.")
    if not input_path.is_file():
        raise FileNotFoundError(f"Input .obj file not found: {input_path}")

    curve = Curve.from_obj(input_path)
    closed = curve.closed

    Abar = _build_preconditioner_matrix(curve, args.preconditioner)
    preconditioner_name = args.preconditioner
    energy, kernel_name = _build_energy(
        args.energy,
        device=args.device,
        coulomb_alpha=args.coulomb_alpha,
        tpe_alpha=args.tpe_alpha,
        tpe_beta=args.tpe_beta,
    )

    stepper = Stepper(
        energy=energy,
        stop_tol=args.stop_tol,
        constraint_tol=args.constraint_tol,
        armijo_alpha=args.armijo_alpha,
        backtrack_beta=args.backtrack_beta,
        max_backtracks=args.max_backtracks,
        max_newton_iters=args.max_newton_iters,
    )
    flow = GradientFlow(stepper=stepper, T=args.iters, verbose=args.verbose)

    traj, energies, grads, step_durations, converged = flow.generate_traj(curve, Abar)

    output_path = _npz_output_path(
        input_path,
        preconditioner_name,
        kernel_name,
    )

    save_gradient_flow_run(
        output_path,
        traj=traj,
        energies=energies,
        grads=grads,
        step_durations=step_durations,
        preconditioner_name=preconditioner_name,
        kernel_name=kernel_name,
        coulomb_alpha=args.coulomb_alpha,
        tpe_alpha=args.tpe_alpha,
        tpe_beta=args.tpe_beta,
        closed=closed,
        max_iters=args.iters,
        stop_tol=args.stop_tol,
        constraint_tol=args.constraint_tol,
        armijo_alpha=args.armijo_alpha,
        backtrack_beta=args.backtrack_beta,
        max_backtracks=args.max_backtracks,
        max_newton_iters=args.max_newton_iters,
        device=args.device,
        converged=converged
    )

    print(f"Saved run to {output_path}")

    if args.save_obj_frames:

        save_obj_frames(
            traj=traj,
            closed=closed,
            saved_npz_path=output_path,
        )
        print(f"Saved OBJ frames to {output_path.parent}")

if __name__ == "__main__":
    main()