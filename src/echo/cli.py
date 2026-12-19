"""Command-line interface: ``echo-ad <command> --help`` for details."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from echo.config import Config, load_config
from echo.datasets import mimii

log = logging.getLogger("echo")


def _config(path: str | None) -> Config:
    return load_config(path) if path else Config()


def _single_group(recordings: list[mimii.Recording]) -> list[mimii.Recording]:
    groups = sorted({r.group for r in recordings})
    if len(groups) != 1:
        raise SystemExit(
            f"manifest covers {len(groups)} machines {groups}; "
            "train one model per machine (use `split --group`)"
        )
    return recordings


def cmd_split(args: argparse.Namespace) -> None:
    recordings = mimii.discover(args.root)
    if args.group:
        recordings = [r for r in recordings if r.group == args.group]
    if not recordings:
        raise SystemExit("no recordings found; check --root and --group")
    recordings = mimii.split(recordings, val_fraction=args.val_fraction, seed=args.seed)
    mimii.write_manifest(recordings, args.out)
    counts = {s: len(mimii.select(recordings, split=s)) for s in mimii.SPLITS}
    log.info("wrote %s %s", args.out, counts)


def cmd_train(args: argparse.Namespace) -> None:
    recordings = _single_group(mimii.read_manifest(args.manifest))
    cfg = _config(args.config)
    root, out_dir = Path(args.root), Path(args.out)
    if args.model == "autoencoder":
        from echo.training.autoencoder import train_autoencoder

        out = train_autoencoder(recordings, root, cfg, out_dir, args.jobs, args.device)
    else:
        from echo.training.baseline import train_baseline

        out = train_baseline(recordings, root, cfg, out_dir, args.model, args.jobs)
    log.info("saved model to %s", out)


def cmd_evaluate(args: argparse.Namespace) -> None:
    from echo.datasets.synthetic import read_events
    from echo.evaluation.run import evaluate

    recordings = mimii.read_manifest(args.manifest)
    events = read_events(args.events) if args.events else None
    report = evaluate(Path(args.model_dir), recordings, Path(args.root), events, args.jobs)
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text)


def cmd_make_synthetic(args: argparse.Namespace) -> None:
    from echo.datasets.synthetic import make_dataset

    events = make_dataset(
        args.out,
        n_machines=args.machines,
        n_normal=args.normal,
        n_abnormal=args.abnormal,
        seconds=args.seconds,
        seed=args.seed,
    )
    log.info("wrote %s with %d injected faults", args.out, len(events))


def cmd_predict(args: argparse.Namespace) -> None:
    from echo.inference import Predictor

    prediction = Predictor.from_dir(args.model_dir).predict(Path(args.file))
    print(json.dumps(prediction.to_dict(), indent=2))


def cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    from echo.inference.api import Settings, create_app

    settings = Settings.from_env(model_dir=args.model_dir)
    log.info("dashboard: http://%s:%d", args.host, args.port)
    # ws_max_size: uvicorn drops WebSocket frames over 1 MiB before they reach the app
    uvicorn.run(create_app(settings), host=args.host, port=args.port, ws_max_size=1 << 20)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="echo-ad", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("split", help="discover MIMII files and write a split manifest")
    p.add_argument("--root", required=True, help="folder containing the unzipped dataset")
    p.add_argument("--out", required=True, help="manifest CSV to write")
    p.add_argument("--group", help="keep one machine, e.g. fan/id_00")
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_split)

    p = sub.add_parser("train", help="train a model on the normal clips of a manifest")
    p.add_argument("--manifest", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--out", required=True, help="model directory to create")
    p.add_argument(
        "--model", default="isolation_forest", help="isolation_forest, gmm or autoencoder"
    )
    p.add_argument("--device", help="torch device for the autoencoder (default: auto)")
    p.add_argument("--config", help="TOML config (defaults to built-in values)")
    p.add_argument("--jobs", type=int, default=1, help="parallel feature extraction")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("evaluate", help="score the test split and report metrics")
    p.add_argument("--model-dir", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--events", help="events.csv with fault times, enables localisation metrics")
    p.add_argument("--out", help="also write the JSON report here")
    p.add_argument("--jobs", type=int, default=1)
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("make-synthetic", help="generate machine audio with timed faults")
    p.add_argument("--out", required=True)
    p.add_argument("--machines", type=int, default=2)
    p.add_argument("--normal", type=int, default=60, help="normal clips per machine")
    p.add_argument("--abnormal", type=int, default=20, help="faulty clips per machine")
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_make_synthetic)

    p = sub.add_parser("predict", help="score one audio file and print JSON")
    p.add_argument("--model-dir", required=True)
    p.add_argument("--file", required=True)
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("serve", help="start the API and the live dashboard")
    p.add_argument("--model-dir", help="defaults to $ECHO_MODEL_DIR; optional for live mode")
    p.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 only behind a firewall/proxy")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    args.func(args)


if __name__ == "__main__":
    main()
