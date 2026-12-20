"""Command-line entry point for ParkSense."""

from __future__ import annotations

import argparse
import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from . import __version__
from .config import ConfigError, config_warnings, load_config
from .io_utils import MediaError

LOG_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


def setup_logging(level: str = "INFO", log_dir: str | Path | None = None) -> None:
    root = logging.getLogger()
    if getattr(root, "_parksense_configured", False):
        root.setLevel(getattr(logging, level.upper(), logging.INFO))
        return
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    formatter = logging.Formatter(LOG_FORMAT)
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    root.addHandler(console)
    if log_dir is not None:
        directory = Path(log_dir)
        directory.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            directory / "parksense.log",
            maxBytes=2 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)
    root._parksense_configured = True  # type: ignore[attr-defined]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="parksense",
        description="ParkSense — explainable local smart parking occupancy counter",
    )
    parser.add_argument("--version", action="version", version=f"ParkSense {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="Run the local dashboard server")
    serve.add_argument("--config", default="configs/cameras.yaml", help="Camera configuration YAML")
    serve.add_argument("--data-dir", default="data", help="Folder for DB, logs, baselines and snapshots")
    serve.add_argument("--camera", default=None, help="Camera id to activate (default: config default)")
    serve.add_argument("--host", default="127.0.0.1", help="Bind address (default: localhost only)")
    serve.add_argument("--port", type=int, default=8000, help="Port (default: 8000)")
    serve.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    serve.add_argument("--retention-days", type=int, default=30, help="Days of samples/events to keep")


    evaluate = sub.add_parser("evaluate", help="Score detector predictions against a labels JSON file")
    evaluate.add_argument("--config", default="configs/cameras.yaml", help="Camera configuration YAML")
    evaluate.add_argument("--camera", required=True, help="Camera id to evaluate")
    evaluate.add_argument("--labels", required=True, help="Labels JSON (see docs/EVALUATION.md)")
    evaluate.add_argument("--out", default=None, help="Write JSON + Markdown report to this path")
    evaluate.add_argument("--kind", default=None, choices=["video", "images"], help="Override labels kind")
    evaluate.add_argument(
        "--no-smoothing",
        action="store_true",
        help="Disable temporal smoothing (single-frame baseline for comparison)",
    )

    labels = sub.add_parser("label-template", help="Sample frames and create a manual-label template")
    labels.add_argument("--config", default="configs/cameras.yaml", help="Camera configuration YAML")
    labels.add_argument("--camera", required=True, help="Camera id")
    labels.add_argument("--count", type=int, default=16, help="Number of frames to sample (video)")
    labels.add_argument("--out", default=None, help="Output folder (default: data/validation/<camera>)")

    check = sub.add_parser("check", help="Validate configuration, media paths and ROI geometry")
    check.add_argument("--config", default="configs/cameras.yaml", help="Camera configuration YAML")
    check.add_argument("--strict", action="store_true", help="Exit non-zero on warnings as well as errors")
    return parser


def _cmd_serve(args: argparse.Namespace) -> int:
    from .api import create_app

    data_dir = Path(args.data_dir).resolve()
    setup_logging(args.log_level, data_dir / "logs")
    log = logging.getLogger("parksense")

    config_path = Path(args.config).resolve()
    if not config_path.exists():
        raise ConfigError(
            f"Configuration file not found: {config_path}. Copy configs/cameras.example.yaml to "
            "configs/cameras.yaml before starting the dashboard."
        )
    config = load_config(config_path)
    warnings = config_warnings(config, config_path)
    for warning in warnings:
        if warning["level"] == "error":
            log.error("Config: %s", warning["message"])
        elif warning["level"] == "warning":
            log.warning("Config: %s", warning["message"])

    import uvicorn

    app = create_app(
        config_path=config_path,
        data_dir=data_dir,
        active_camera=args.camera,
        retention_days=args.retention_days,
    )
    host = args.host
    port = int(args.port)
    log.info("ParkSense %s", __version__)
    log.info("Config: %s", config_path)
    log.info("Data:   %s", data_dir)
    log.info("Open:   http://%s:%d", "127.0.0.1" if host in {"0.0.0.0", "::"} else host, port)
    uvicorn.run(app, host=host, port=port, log_level=args.log_level.lower())
    return 0



def _cmd_evaluate(args: argparse.Namespace) -> int:
    from .evaluation import run_evaluation

    setup_logging("WARNING")
    command = "python -m parksense evaluate " + " ".join(
        piece
        for piece in [
            f"--config {args.config}",
            f"--camera {args.camera}",
            f"--labels {args.labels}",
            f"--out {args.out}" if args.out else "",
            f"--kind {args.kind}" if args.kind else "",
            "--no-smoothing" if args.no_smoothing else "",
        ]
        if piece
    )
    report = run_evaluation(
        args.config,
        args.camera,
        args.labels,
        args.out,
        smoothing=not args.no_smoothing,
        kind=args.kind,
        reproduce_command=command,
    )
    overall = report["metrics"]["overall"]
    print(f"\nEvaluation — {report['camera_name']} ({report['camera_id']})")
    if report.get("camera_synthetic"):
        print("  NOTE: synthetic camera — pipeline validation only, NOT real-world accuracy.")
    print(f"  Kind: {report['kind']} | smoothing: {report['smoothing']}")
    print(f"  Labels scored: {overall['total_labels']} across {report['frames_evaluated']} frame(s)/image(s)")
    print(f"  Accuracy (decisive): {overall['accuracy_decisive']}  strict: {overall['accuracy_strict']}")
    print(f"  Coverage: {overall['coverage']}  uncertain rate: {overall['uncertain_rate']}")
    for cls in ("occupied", "free"):
        metrics = overall["classes"][cls]
        print(
            f"  {cls:8s}: precision={metrics['precision']} recall={metrics['recall']} "
            f"f1={metrics['f1']} support={metrics['support']}"
        )
    print("  Confusion matrix (rows=truth, cols=occupied/free/uncertain):")
    for row_label, row in zip(
        overall["confusion_matrix"]["truth_rows"],
        overall["confusion_matrix"]["matrix"],
        strict=True,
    ):
        print(f"    {row_label:8s}: {row}")
    if report.get("warnings"):
        print("  Warnings:")
        for warning in report["warnings"]:
            print(f"    - {warning}")
    if args.out:
        out = Path(args.out)
        print(f"\n  JSON report:     {out}")
        print(f"  Markdown report: {out.with_suffix('.md')}")
    return 0


def _cmd_label_template(args: argparse.Namespace) -> int:
    from .labeling import make_label_template

    setup_logging("WARNING")
    make_label_template(args.config, args.camera, count=args.count, out_dir=args.out, verbose=True)
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    from .sources import make_source

    config_path = Path(args.config).resolve()
    config = load_config(config_path)
    warnings = config_warnings(config, config_path)
    print(f"Config: {config_path}")
    print(f"Cameras: {len(config.cameras)}  (default: {config.default_camera or 'first camera'})")
    for camera in config.cameras:
        try:
            source = make_source(camera.source, config_path)
            info = source.info()
            if hasattr(source, "release"):
                source.release()
            media = f"{info['kind']} {info['width']}x{info['height']}"
            if info.get("duration_seconds"):
                media += f", {info['duration_seconds']}s @ {info['fps']} fps"
            print(
                f"  - {camera.id}: {camera.name} | {media} | bays={len(camera.bays)} "
                f"| baseline={'yes' if camera.detection.baseline.path else 'no'}"
            )
        except MediaError as exc:
            warnings.append(
                {"level": "error", "camera_id": camera.id, "message": f"Media could not be opened: {exc}"}
            )
            print(f"  - {camera.id}: MEDIA ERROR")
    for warning in warnings:
        print(f"  [{warning['level'].upper()}] {warning.get('camera_id') or 'global'}: {warning['message']}")
    errors = [w for w in warnings if w["level"] == "error"]
    if errors:
        print(f"FAILED: {len(errors)} error(s).")
        return 1
    if args.strict and warnings:
        print(f"STRICT: {len(warnings)} warning(s)/info message(s).")
        return 1
    print("OK: configuration and media checks passed.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "serve":
            return _cmd_serve(args)
        if args.command == "evaluate":
            return _cmd_evaluate(args)
        if args.command == "label-template":
            return _cmd_label_template(args)
        if args.command == "check":
            return _cmd_check(args)
        parser.print_help()
        return 2
    except (ConfigError, MediaError, FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:  # pragma: no cover
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
