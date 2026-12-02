"""Command-line tools for NumPy phase-step archives."""

import argparse
from dataclasses import fields
from pathlib import Path
import tempfile
from zipfile import BadZipFile

import numpy as np

from .fit import fit_phase


def _save(path, arrays):
    """Write the archive to a temporary sibling before replacing the output."""
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.",
                                         suffix=".npz", delete=False) as temp:
            temp_path = Path(temp.name)
            np.savez(temp, **arrays)
        temp_path.replace(path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def _read(path):
    with path.open("rb") as stream:
        data = np.load(stream, allow_pickle=False)
        if not isinstance(data, np.lib.npyio.NpzFile):
            raise ValueError("input must be an NPZ archive")
        with data:
            arrays = {name: data[name] for name in ("frames", "steps")}
            for name in ("valid", "standard_deviation"):
                if name in data:
                    arrays[name] = data[name]
    return arrays


def _demo():
    rng = np.random.default_rng(13)
    x, y = np.meshgrid(np.linspace(-1, 1, 120), np.linspace(-1, 1, 80))
    reference = 2.9 * x + 0.7 * y
    steps = np.array([0.0, 0.43, 1.26, 2.4, 3.3, 4.6, 5.9])
    sigma = np.linspace(0.25, 0.6, steps.size)
    frames = 70 + 20 * np.cos(steps[:, None, None] + reference)
    frames += rng.normal(size=frames.shape) * sigma[:, None, None]
    valid = np.ones(frames.shape, dtype=bool)
    valid[1, :, 2::4] = False
    return {"frames": frames, "steps": steps, "standard_deviation": sigma,
            "valid": valid, "reference_phase": reference}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="write a reproducible synthetic example")
    demo.add_argument("output", type=Path)
    fit = commands.add_parser("fit", help="fit the frames in an existing NPZ archive")
    fit.add_argument("input", type=Path)
    fit.add_argument("output", type=Path)
    fit.add_argument("--min-amplitude", type=float, default=0.0)
    fit.add_argument("--rcond", type=float, default=1e-10)
    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            _save(args.output, _demo())
        else:
            if args.input.resolve() == args.output.resolve():
                raise ValueError("choose an output path different from the input")
            result = fit_phase(**_read(args.input), min_amplitude=args.min_amplitude,
                               rcond=args.rcond)
            _save(args.output, {field.name: getattr(result, field.name) for field in fields(result)})
    except (OSError, ValueError, KeyError, BadZipFile, EOFError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
