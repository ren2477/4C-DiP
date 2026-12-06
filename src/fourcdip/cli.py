"""Portable NumPy-file interface to the frozen research implementation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from . import __version__


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Audit or repair a (Z,Y,X,3) displacement array in voxel units.")
    p.add_argument("--version", action="version", version=f"4C-DiP {__version__}")
    commands = p.add_subparsers(dest="command", required=True)
    audit = commands.add_parser("audit", help="Check the stored float32 field with two evaluators")
    audit.add_argument("input", type=Path)
    audit.add_argument("--output", type=Path, help="Optional certificate JSON path")
    audit.add_argument("--epsilon", type=float, default=0.01)
    audit.add_argument("--threads", type=int, default=4)
    repair = commands.add_parser("repair", help="Initialize, refine, serialize and recertify a field")
    repair.add_argument("input", type=Path)
    repair.add_argument("--output", type=Path, required=True, help="New output directory")
    repair.add_argument("--preset", choices=["mmwhs", "acdc", "lpba"], default="mmwhs")
    repair.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    repair.add_argument("--epsilon", type=float, default=0.01)
    repair.add_argument("--cycles", type=int, default=12)
    repair.add_argument("--threads", type=int, default=4)
    repair.add_argument("--initializer", type=Path, help="Optional certified float32 initializer array")
    repair.add_argument("--skip-free-vector", action="store_true", help="Omit the optional search stage; changes the MM-WHS/ACDC pipeline")
    demo = commands.add_parser("demo", help="Generate a tiny synthetic fold and repair it on CPU")
    demo.add_argument("--output", type=Path, default=Path("runs/synthetic_demo"))
    demo.add_argument("--cycles", type=int, default=2)
    demo.add_argument("--threads", type=int, default=1)
    return p


def main(argv=None) -> int:
    p = parser()
    args = p.parse_args(argv)
    try:
        import numpy as np
        import torch
        from .api import audit, repair

        if args.threads < 1:
            raise ValueError("--threads must be positive")
        torch.set_num_threads(args.threads)
        if args.command == "audit":
            result = audit(np.load(args.input, allow_pickle=False), epsilon=args.epsilon)
            if args.output:
                _write_json(args.output, result)
            print(json.dumps(result, indent=2, allow_nan=False))
            return 0 if result["certified"] else 1
        if args.command == "repair":
            initial = None if args.initializer is None else np.load(args.initializer, allow_pickle=False)
            result = repair(np.load(args.input, allow_pickle=False), args.output,
                            preset=args.preset, device=args.device, epsilon=args.epsilon,
                            cycles=args.cycles, threads=args.threads,
                            free_vector=not args.skip_free_vector, initializer=initial)
        else:
            args.output.mkdir(parents=True, exist_ok=False)
            field = np.zeros((7, 8, 9, 3), dtype=np.float32)
            field[3, 4, 4, 0] = -1.25
            np.save(args.output / "input.npy", field)
            before = audit(field)
            result = repair(field, args.output / "repair", preset="lpba", device="cpu",
                            cycles=args.cycles, threads=args.threads)
            result = {"example": "synthetic smoke test, not a paper cohort", "before": before, "repair": result}
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (TypeError, ValueError, OSError, RuntimeError) as error:
        print(f"fourcdip: {error}", file=sys.stderr)
        return 2

