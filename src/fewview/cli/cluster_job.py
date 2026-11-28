#!/usr/bin/env python3
"""Create a Slurm array job that renders an EMRI animation on a GPU cluster."""

from __future__ import annotations

import argparse
import hashlib
import shlex
import stat
import sys
import textwrap
from pathlib import Path
from tempfile import TemporaryDirectory

from fewview import OPACITY_PROFILES, available_color_schemes
from fewview._core import _resolve_opacity_profile
from fewview.cli import SEGMENT_RENDER_VERSION, add_logo_argument


DEFAULT_FRAMES = 1000
# How many array tasks run at once when --max-concurrent is not given.
DEFAULT_CONCURRENCY = 8

RENDER_KEYS = (
    "segments",
    "frames",
    "fps",
    "component",
    "flux_mode_combination",
    "wave_cycles",
    "animation_cycles",
    "max_delay",
    "start_time",
    "end_time",
    "normalization_time",
    "normalization_samples",
    "resolution",
    "angular_sampling",
    "polar_samples",
    "azimuthal_samples",
    "inner_window_fraction",
    "outer_window_fraction",
    "opacity_profile",
    "color_scheme",
    "presentation",
    "color_exposure",
    "background_color",
    "opacity",
    "shell_count",
    "shell_min",
    "shell_max",
    "shell_width",
    "shell_opacity_floor",
    "shell_glow",
    "smooth_sigma",
    "opacity_unit_distance",
    "width",
    "height",
    "image_scale",
    "camera_view",
    "camera_zoom",
    "camera_orbit",
    "camera_azimuth",
    "camera_elevation",
    "camera_latitude",
    "camera_longitude",
    "camera_latitude_end",
    "camera_longitude_end",
    "camera_zoom_end",
    "camera_loop",
    "starfield",
    "star_count",
    "bodies",
    "trajectory",
    "waveform_panel",
    "waveform_transparent",
    "trajectory_tail_cycles",
    "trajectory_line_width",
    "trajectory_color",
    "body_exaggeration",
    "trajectory_tube",
    "source_glow",
    "orbit_display_radius",
    "waveform_fraction",
    "logo",
    "waveform_glow",
    "waveform_font_style",
    "waveform_style_file",
)


def _positive(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def _positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0.0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def _resolve(project_dir: Path, value: Path) -> Path:
    return (project_dir / value).resolve() if not value.is_absolute() else value


def _module_lines(modules: list[str]) -> str:
    if not modules:
        return ""
    return "\n".join(f"module load {shlex.quote(module)}" for module in modules)


def _activate_lines(venv: Path | None, conda_env: str | None) -> str:
    if conda_env is not None:
        # `conda activate` accepts either an environment name or a full prefix
        # path. In a non-interactive Slurm shell conda has usually not been
        # initialised, so source its hook first; `conda info --base` resolves
        # the install even when only the `conda` shell function is on PATH via
        # a loaded module.
        env = shlex.quote(conda_env)
        return textwrap.dedent(
            f"""
            if ! command -v conda >/dev/null 2>&1; then
                echo "conda not found; load the conda module first with --module" >&2
                exit 2
            fi
            source "$(conda info --base)/etc/profile.d/conda.sh"
            conda activate {env}
            """
        ).strip()
    activate = venv / "bin" / "activate"
    return textwrap.dedent(
        f"""
        if [[ ! -f {shlex.quote(str(activate))} ]]; then
            echo "Missing Python environment: {activate}" >&2
            exit 2
        fi
        source {shlex.quote(str(activate))}
        """
    ).strip()


def _optional_directive(flag: str, value: str | None) -> list[str]:
    return [f"#SBATCH --{flag}={value}"] if value else []


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "modes_file",
        type=Path,
        help="relativistic-modes.npz produced by fewview-render",
    )
    parser.add_argument(
        "--partition",
        default="gpu",
        help="Slurm partition with GPUs; set to your cluster's GPU partition name",
    )
    parser.add_argument(
        "--preemptible",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "partition may preempt jobs; adds '#SBATCH --requeue' so a "
            "restarted task skips already-completed segments"
        ),
    )
    parser.add_argument(
        "--project-dir",
        type=Path,
        default=Path.cwd(),
        help="working directory for the job (outputs and logs go here)",
    )
    parser.add_argument(
        "--job-dir",
        type=Path,
        default=Path("fewview-render-job"),
    )
    environment = parser.add_mutually_exclusive_group()
    environment.add_argument(
        "--venv",
        type=Path,
        default=Path(".venv"),
        help="virtualenv to source (default); ignored when --conda-env is set",
    )
    environment.add_argument(
        "--conda-env",
        default=None,
        help="conda environment name or prefix path to activate instead of a venv",
    )
    parser.add_argument("--module", action="append", default=[])
    parser.add_argument(
        "--account",
        default=None,
        help="Slurm account authorized for the selected GPU partition",
    )
    parser.add_argument(
        "--merge-account",
        default=None,
        help="optional separate account for the CPU merge job",
    )
    parser.add_argument(
        "--merge-partition",
        default=None,
        help="optional CPU partition for the merge job",
    )
    parser.add_argument("--mail-user", default=None)
    parser.add_argument("--job-name", default="emri-render")
    parser.add_argument("--segments", type=_positive, default=10)
    parser.add_argument("--max-concurrent", type=_positive, default=None)
    parser.add_argument("--cpus-per-task", type=_positive, default=8)
    parser.add_argument("--memory", default="64G")
    parser.add_argument("--time", default="02:00:00")
    parser.add_argument(
        "--headless-backend",
        choices=("egl", "auto", "xvfb"),
        default="egl",
    )

    render = parser.add_argument_group("render settings")
    length = render.add_mutually_exclusive_group()
    length.add_argument(
        "--frames",
        type=_positive,
        default=None,
        help=f"total rendered frames (default {DEFAULT_FRAMES})",
    )
    length.add_argument(
        "--duration",
        type=_positive_float,
        default=None,
        help=(
            "movie playback length in seconds; sets --frames to duration x fps. "
            "This is how long the movie runs, not how much inspiral it covers, "
            "which is --animation-cycles"
        ),
    )
    render.add_argument("--fps", type=_positive, default=30)
    render.add_argument(
        "--component",
        choices=("plus", "cross", "amplitude", "energy_flux"),
        default="plus",
    )
    render.add_argument(
        "--flux-mode-combination",
        choices=("coherent", "incoherent"),
        default="coherent",
    )
    render.add_argument("--wave-cycles", type=float, default=1.5)
    render.add_argument("--animation-cycles", type=float, default=8.0)
    render.add_argument("--max-delay", type=float, default=None)
    render.add_argument("--start-time", type=float, default=None)
    render.add_argument("--end-time", type=float, default=None)
    render.add_argument("--normalization-time", type=float, default=None)
    render.add_argument("--normalization-samples", type=_positive, default=9)
    render.add_argument("--resolution", type=_positive, default=300)
    render.add_argument(
        "--angular-sampling",
        choices=("cartesian", "spherical"),
        default="cartesian",
    )
    render.add_argument("--polar-samples", type=_positive, default=200)
    render.add_argument("--azimuthal-samples", type=_positive, default=200)
    render.add_argument("--inner-window-fraction", type=float, default=0.10)
    render.add_argument("--outer-window-fraction", type=float, default=0.10)
    render.add_argument(
        "--opacity-profile",
        choices=OPACITY_PROFILES,
        default=None,
        help="defaults to flux_layers for energy_flux and shells otherwise",
    )
    render.add_argument(
        "--color-scheme",
        choices=available_color_schemes(),
        default="rainbow",
    )
    render.add_argument(
        "--presentation",
        choices=("balanced", "dramatic", "shells_dramatic"),
        default="shells_dramatic",
    )
    render.add_argument("--color-exposure", type=float, default=None)
    render.add_argument("--background-color", default=None)
    render.add_argument("--opacity", type=float, default=0.30)
    render.add_argument("--shell-count", type=_positive, default=7)
    render.add_argument("--shell-min", type=float, default=0.10)
    render.add_argument("--shell-max", type=float, default=0.92)
    render.add_argument("--shell-width", type=float, default=0.075)
    render.add_argument("--shell-opacity-floor", type=float, default=0.16)
    render.add_argument("--shell-glow", type=float, default=0.12)
    render.add_argument("--smooth-sigma", type=float, default=1.20)
    render.add_argument("--opacity-unit-distance", type=float, default=None)
    render.add_argument("--width", type=_positive, default=1280)
    render.add_argument("--height", type=_positive, default=720)
    render.add_argument("--image-scale", type=_positive, default=1)
    render.add_argument(
        "--camera-view",
        choices=("oblique", "face_on"),
        default="oblique",
    )
    render.add_argument("--camera-zoom", type=float, default=0.95)
    render.add_argument(
        "--camera-orbit",
        type=float,
        default=0.0,
        help="animate a pure azimuth sweep (degrees) over the movie",
    )
    render.add_argument(
        "--camera-azimuth",
        type=float,
        default=0.0,
        help="relative azimuth offset (degrees) on top of --camera-view",
    )
    render.add_argument(
        "--camera-elevation",
        type=float,
        default=0.0,
        help="relative elevation offset (degrees) on top of --camera-view",
    )
    render.add_argument(
        "--camera-latitude",
        type=float,
        default=None,
        help="absolute camera latitude (degrees above the equatorial plane)",
    )
    render.add_argument(
        "--camera-longitude",
        type=float,
        default=None,
        help="absolute camera azimuth (degrees from +x); pairs with --camera-latitude",
    )
    render.add_argument(
        "--camera-latitude-end",
        type=float,
        default=None,
        help="fly the camera to this latitude by the final frame (the peak with --camera-loop)",
    )
    render.add_argument(
        "--camera-longitude-end",
        type=float,
        default=None,
        help="fly the camera to this longitude by the final frame",
    )
    render.add_argument(
        "--camera-zoom-end",
        type=float,
        default=None,
        help="zoom factor to reach by the final frame (larger = more magnified)",
    )
    render.add_argument(
        "--camera-loop",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="fly a full 360 degrees back to the start, rising to --camera-latitude-end and back",
    )
    render.add_argument(
        "--starfield", action=argparse.BooleanOptionalAction, default=None
    )
    render.add_argument("--star-count", type=_positive, default=None)
    render.add_argument(
        "--bodies", action=argparse.BooleanOptionalAction, default=True
    )
    render.add_argument(
        "--trajectory", action=argparse.BooleanOptionalAction, default=True
    )
    render.add_argument(
        "--waveform-panel", action=argparse.BooleanOptionalAction, default=True
    )
    render.add_argument(
        "--waveform-transparent",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="composite the strain panel over the scene (default) instead of an opaque strip",
    )
    render.add_argument("--trajectory-tail-cycles", type=float, default=2.0)
    render.add_argument("--trajectory-line-width", type=float, default=1.6)
    render.add_argument("--trajectory-color", default="#00b7ff")
    render.add_argument("--body-exaggeration", type=float, default=2.0)
    render.add_argument(
        "--source-glow",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="shade the primary and render the trajectory as a glowing 3D tube",
    )
    render.add_argument(
        "--trajectory-tube",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    render.add_argument("--orbit-display-radius", type=float, default=0.25)
    render.add_argument("--waveform-fraction", type=float, default=0.22)
    render.add_argument(
        "--waveform-glow",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="add an ice-blue glow to the elapsed part of the strain trace",
    )
    render.add_argument(
        "--waveform-font-style",
        choices=("latex", "sans"),
        default="latex",
    )
    render.add_argument("--waveform-style-file", type=Path, default=None)
    render.add_argument(
        "--output-name",
        default="relativistic-emri-animation.mp4",
    )
    add_logo_argument(parser)
    return parser


def _worker_arguments(
    args: argparse.Namespace, modes: Path, segments_dir: Path
) -> list[str]:
    values = [
        str(modes),
        "--output-dir",
        str(segments_dir),
        "--logo", args.logo,
        "--segments",
        str(args.segments),
        "--frames",
        str(args.frames),
        "--fps",
        str(args.fps),
        "--component",
        args.component,
        "--flux-mode-combination",
        args.flux_mode_combination,
        "--wave-cycles",
        str(args.wave_cycles),
        "--animation-cycles",
        str(args.animation_cycles),
        "--resolution",
        str(args.resolution),
        "--angular-sampling",
        args.angular_sampling,
        "--polar-samples",
        str(args.polar_samples),
        "--azimuthal-samples",
        str(args.azimuthal_samples),
        "--inner-window-fraction",
        str(args.inner_window_fraction),
        "--outer-window-fraction",
        str(args.outer_window_fraction),
        "--opacity-profile",
        _resolve_opacity_profile(args.component, args.opacity_profile, default="shells"),
        "--color-scheme",
        args.color_scheme,
        "--presentation",
        args.presentation,
        "--opacity",
        str(args.opacity),
        "--shell-count",
        str(args.shell_count),
        "--shell-min",
        str(args.shell_min),
        "--shell-max",
        str(args.shell_max),
        "--shell-width",
        str(args.shell_width),
        "--shell-opacity-floor",
        str(args.shell_opacity_floor),
        "--shell-glow",
        str(args.shell_glow),
        "--smooth-sigma",
        str(args.smooth_sigma),
        "--normalization-samples",
        str(args.normalization_samples),
        "--width",
        str(args.width),
        "--height",
        str(args.height),
        "--image-scale",
        str(args.image_scale),
        "--camera-view",
        args.camera_view,
        "--camera-orbit",
        str(args.camera_orbit),
        "--camera-azimuth",
        str(args.camera_azimuth),
        "--camera-elevation",
        str(args.camera_elevation),
        "--trajectory-tail-cycles",
        str(args.trajectory_tail_cycles),
        "--trajectory-line-width",
        str(args.trajectory_line_width),
        "--trajectory-color",
        str(args.trajectory_color),
        "--body-exaggeration",
        str(args.body_exaggeration),
        "--orbit-display-radius",
        str(args.orbit_display_radius),
        "--waveform-fraction",
        str(args.waveform_fraction),
        "--waveform-font-style",
        args.waveform_font_style,
        "--bodies" if args.bodies else "--no-bodies",
        "--trajectory" if args.trajectory else "--no-trajectory",
        "--trajectory-tube" if args.trajectory_tube else "--no-trajectory-tube",
        "--waveform-panel" if args.waveform_panel else "--no-waveform-panel",
        "--camera-loop" if args.camera_loop else "--no-camera-loop",
        "--waveform-transparent"
        if args.waveform_transparent
        else "--no-waveform-transparent",
    ]
    if args.source_glow:
        values.append("--source-glow")
    if args.waveform_glow:
        values.append("--waveform-glow")
    if args.starfield is not None:
        values.append("--starfield" if args.starfield else "--no-starfield")
    if args.waveform_style_file is not None:
        values.extend(("--waveform-style-file", str(args.waveform_style_file)))
    for name in (
        "max_delay",
        "start_time",
        "end_time",
        "normalization_time",
        "opacity_unit_distance",
        "color_exposure",
        "background_color",
        "camera_zoom",
        "camera_latitude",
        "camera_longitude",
        "camera_latitude_end",
        "camera_longitude_end",
        "camera_zoom_end",
        "star_count",
    ):
        value = getattr(args, name)
        if value is not None:
            values.extend((f"--{name.replace('_', '-')}", str(value)))
    return values


def _run_fingerprint(args, render_keys, modes, mode_stat, style_bytes=None):
    """Return a short hash identifying the render configuration."""
    # Omit disabled glow flags so renders from before each option can resume.
    render_keys = tuple(
        key for key in render_keys
        if key not in ("source_glow", "waveform_glow") or getattr(args, key)
    )
    fingerprint_source = repr(
        (
            SEGMENT_RENDER_VERSION,
            str(modes),
            mode_stat.st_size,
            mode_stat.st_mtime_ns,
            tuple((key, getattr(args, key)) for key in render_keys),
        )
    )
    digest = hashlib.sha256(fingerprint_source.encode("utf-8"))
    if style_bytes is not None:
        digest.update(style_bytes)
    return digest.hexdigest()[:12]


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.opacity_profile = _resolve_opacity_profile(
        args.component, args.opacity_profile, default="shells"
    )
    # Resolve the movie length down to a frame count before it reaches the run
    # fingerprint and the worker, so --duration 60 and the --frames it implies
    # describe the same render and reuse the same segment directory.
    if args.duration is not None:
        args.frames = round(args.duration * args.fps)
    elif args.frames is None:
        args.frames = DEFAULT_FRAMES
    project = args.project_dir.resolve()
    modes = _resolve(project, args.modes_file)
    job_dir = _resolve(project, args.job_dir)
    # A conda env is activated by name/prefix, so there is no venv path to
    # resolve or require on disk.
    venv = None if args.conda_env else _resolve(project, args.venv)
    if args.waveform_style_file is not None:
        args.waveform_style_file = _resolve(project, args.waveform_style_file)
    # The render and merge steps are FEWview console scripts, resolved from the
    # activated environment's PATH rather than from a source checkout.
    worker = "fewview-cluster-segment"
    merger = "fewview-cluster-merge"
    required_paths = [modes]
    if args.waveform_style_file is not None:
        required_paths.append(args.waveform_style_file)
    for required in required_paths:
        if not required.is_file():
            raise SystemExit(f"Expected a file at {required}")
    if args.frames < 2 * args.segments:
        raise SystemExit(
            f"Use at least two frames per segment: {args.frames} frames at "
            f"{args.fps} fps do not cover {args.segments} segments"
        )
    if args.width % 2 or args.height % 2:
        raise SystemExit("MP4 width and height must both be even")

    concurrency = min(
        args.segments,
        args.max_concurrent or DEFAULT_CONCURRENCY,
    )
    mode_stat = modes.stat()
    style_bytes = args.waveform_style_file.read_bytes() if args.waveform_style_file else None
    run_id = _run_fingerprint(args, RENDER_KEYS, modes, mode_stat, style_bytes)
    logs_dir = job_dir / "logs"
    segments_dir = job_dir / "segments" / run_id
    logs_dir.mkdir(parents=True, exist_ok=True)
    segments_dir.mkdir(parents=True, exist_ok=True)
    if style_bytes is not None:
        # Queued and requeued workers must all read the style used for this run ID.
        args.waveform_style_file = segments_dir / "waveform.mplstyle"
        with TemporaryDirectory(dir=segments_dir) as staging:
            style = Path(staging) / "waveform.mplstyle"
            style.write_bytes(style_bytes)
            style.replace(args.waveform_style_file)
    output = job_dir / args.output_name

    module_lines = _module_lines(args.module)
    activate_lines = _activate_lines(venv, args.conda_env)
    render_account = _optional_directive("account", args.account)
    merge_account = _optional_directive("account", args.merge_account)
    mail = (
        [
            f"#SBATCH --mail-user={args.mail_user}",
            "#SBATCH --mail-type=END,FAIL",
        ]
        if args.mail_user
        else []
    )
    requeue = ["#SBATCH --requeue"] if args.preemptible else []
    backend = ""
    runner_prefix = ""
    if args.headless_backend == "egl":
        backend = "export VTK_DEFAULT_OPENGL_WINDOW=vtkEGLRenderWindow"
    elif args.headless_backend == "xvfb":
        runner_prefix = "xvfb-run -a "

    worker_values = _worker_arguments(args, modes, segments_dir)
    worker_command = (
        f"srun --ntasks=1 {runner_prefix}{shlex.quote(worker)} "
        f"{shlex.join(worker_values)} "
        '--segment-index "${SLURM_ARRAY_TASK_ID}"'
    )
    render_directives = [
        f"#SBATCH --job-name={args.job_name}",
        f"#SBATCH --partition={args.partition}",
        f"#SBATCH --array=0-{args.segments - 1}%{concurrency}",
        "#SBATCH --nodes=1",
        "#SBATCH --ntasks=1",
        f"#SBATCH --cpus-per-task={args.cpus_per_task}",
        f"#SBATCH --mem={args.memory}",
        "#SBATCH --gres=gpu:1",
        f"#SBATCH --time={args.time}",
        f"#SBATCH --output={logs_dir}/render_%A_%a.out",
        f"#SBATCH --error={logs_dir}/render_%A_%a.err",
        *render_account,
        *mail,
        *requeue,
    ]
    render_body = [
        "set -euo pipefail",
        f"cd {shlex.quote(str(project))}",
        module_lines,
        activate_lines,
        "",
        "export PYVISTA_OFF_SCREEN=true",
        backend,
        'export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"',
        'export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"',
        'export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"',
        'export NUMBA_NUM_THREADS="${SLURM_CPUS_PER_TASK}"',
        "",
        'echo "Node: ${HOSTNAME}"',
        'echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"',
        "nvidia-smi -L",
        "python -c 'import pyvista as pv; print(pv.Report(gpu=True))'",
        worker_command,
    ]
    render_script = "\n".join(
        ["#!/bin/bash", *render_directives, "", *render_body, ""]
    )

    merge_command = shlex.join(
        [
            merger,
            str(segments_dir),
            str(output),
            "--segments",
            str(args.segments),
        ]
    )
    merge_directives = [
        f"#SBATCH --job-name={args.job_name}-merge",
        *_optional_directive("partition", args.merge_partition),
        "#SBATCH --nodes=1",
        "#SBATCH --ntasks=1",
        "#SBATCH --cpus-per-task=2",
        "#SBATCH --mem=4G",
        "#SBATCH --time=00:30:00",
        f"#SBATCH --output={logs_dir}/merge_%j.out",
        f"#SBATCH --error={logs_dir}/merge_%j.err",
        *merge_account,
        *mail,
    ]
    merge_body = [
        "set -euo pipefail",
        f"cd {shlex.quote(str(project))}",
        module_lines,
        activate_lines,
        merge_command,
    ]
    merge_script = "\n".join(
        ["#!/bin/bash", *merge_directives, "", *merge_body, ""]
    )

    render_path = job_dir / "render_array.slurm"
    merge_path = job_dir / "merge.slurm"
    submit_path = job_dir / "submit.sh"
    render_path.write_text(render_script, encoding="utf-8")
    merge_path.write_text(merge_script, encoding="utf-8")
    merge_submit = (
        'merge_id=$(sbatch --parsable --dependency="afterok:${render_id}" '
        f"{shlex.quote(str(merge_path))})"
    )
    submit_path.write_text(
        textwrap.dedent(
            f"""\
            #!/bin/bash
            set -euo pipefail
            render_id=$(sbatch --parsable {shlex.quote(str(render_path))})
            render_id=${{render_id%%;*}}
            {merge_submit}
            merge_id=${{merge_id%%;*}}
            echo "Render array job: ${{render_id}}"
            echo "Merge job: ${{merge_id}}"
            echo "Final movie: {output}"
            """
        ),
        encoding="utf-8",
    )
    submit_path.chmod(submit_path.stat().st_mode | stat.S_IXUSR)

    summary = [
        f"Created {render_path}",
        f"Created {merge_path}",
        f"Created {submit_path}",
        f"Partition: {args.partition}",
        f"Array: {args.segments} segments, up to {concurrency} concurrent",
        f"Movie: {args.frames} frames at {args.fps} fps "
        f"({args.frames / args.fps:.1f} s)",
    ]
    if args.preemptible:
        summary.append(
            "Note: preemptible partition; tasks requeue and skip finished segments."
        )
    summary.append(f"Submit with: {submit_path}")
    sys.stdout.write("\n".join(summary) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
