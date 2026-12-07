"""Run team experiments from data, or validate existing development predictions."""

from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

from . import results
from .provenance import checkpoint_snapshot, collect_training_run

FINAL_INPUT = "base+h1+h3+h4"
MLP_EPOCHS = 100
TREE_ROUNDS = 500
RESULT_FILES = ("predictions.parquet", "monthly_ic.csv", "summary.csv", "audit.json")


def check_output_folder(output: Path) -> bool:
    """Reject incomplete exports before dependency checks, preparation or fitting."""
    if not output.exists():
        return False
    if not output.is_dir():
        raise NotADirectoryError(f"Result folder is not a directory: {output}")
    present = [path.name for path in output.iterdir() if path.is_file()]
    missing = [name for name in RESULT_FILES if not (output / name).is_file()]
    if missing and (present or any((output / name).exists() for name in RESULT_FILES)):
        raise FileExistsError(
            f"Incomplete result folder: {output}. Missing: {', '.join(missing)}. "
            "No training started. Preserve and inspect this folder, then restore the complete "
            "export or move its partial files to a backup before retrying."
        )
    return not missing


def training_commands(root: Path, family: str, device: str) -> tuple[list[list[str]], list[Path]]:
    """Create a fresh-data plan; no historical output directories are inputs."""
    prefix = [sys.executable, "-m"]
    output = root / "outputs/model_results" / family / "rebuild"
    common = ["--root", str(root), "--without-h2", "--execute"]
    if family == "mlp":
        returns, ranking = output / "returns", output / "ranking"
        settings = [
            "--device",
            device,
            "--epochs",
            str(MLP_EPOCHS),
            "--sets",
            FINAL_INPUT,
        ]
        return [
            prefix + ["src.team.dan.training.mlp", "--output", str(returns)] + common + settings,
            prefix
            + [
                "src.team.dan.training.ranking",
                "--output",
                str(ranking),
                "--prepared-cache",
                str(returns / "prepared.pkl"),
            ]
            + common
            + settings,
        ], [returns / "predictions.parquet", ranking / "predictions.parquet"]
    return [
        prefix
        + [
            "src.team.dan.training.trees",
            "--model",
            family,
            "--output",
            str(output),
            "--rounds",
            str(TREE_ROUNDS),
        ]
        + common
    ], [output / "predictions.parquet"]


def require_backend(family: str, device: str) -> None:
    packages = {
        "mlp": ["torch"],
        "catboost": ["catboost"],
        "ebm": ["interpret"],
        "h4": ["lightgbm"],
    }[family]
    missing = [name for name in packages if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError(
            "Training packages missing: "
            + ", ".join(missing)
            + ". Install them in the active Python environment; no fitting started."
        )
    if family == "mlp" and device == "cuda":
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; connect a GPU or use --device cpu.")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("mlp", "catboost", "ebm", "h4"), required=True)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), default=os.environ.get("XGB_DEVICE", "cpu")
    )
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    output = root / "outputs/model_results" / args.model
    existing = check_output_folder(output)
    if args.model == "h4":
        commands = [[sys.executable, "-m", "src.team.dan.h4_standalone", "--root", str(root)]]
        if not existing:
            commands[0].append("--fit")
        sources = []
    elif existing:
        commands, sources = [], [output / "predictions.parquet"]
    else:
        commands, sources = training_commands(root, args.model, args.device)
    print(
        "Mode: " + ("validate saved predictions" if existing else "train from development data"),
        flush=True,
    )
    if not args.execute:
        for command in commands:
            print(subprocess.list2cmdline(command))
        return
    if not existing:
        require_backend(args.model, args.device)
    if args.model == "h4":
        from .h4_standalone import main as run_h4

        run_h4(["--root", str(root), "--execute"] + ([] if existing else ["--fit"]))
        return
    before = checkpoint_snapshot(sources) if not existing else set()
    for command in commands:
        subprocess.run(command, cwd=root, check=True)
    training_run = collect_training_run(root, commands, sources, before) if not existing else None
    results.replay(
        sources,
        results.load_reference(root),
        args.model,
        output,
        execute=True,
        training_run=training_run,
    )


if __name__ == "__main__":
    main()
