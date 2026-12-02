from pathlib import Path
import subprocess
import sys

import numpy as np


def _run(*args: str | Path):
    return subprocess.run([sys.executable, "-m", "fringe_step_fit", *map(str, args)],
                          check=False, capture_output=True, text=True, timeout=30)


def test_demo_round_trip(tmp_path):
    source = tmp_path / "demo.npz"
    output = tmp_path / "fit.npz"

    result = _run("demo", source)
    assert result.returncode == 0, result.stderr
    result = _run("fit", source, output)
    assert result.returncode == 0, result.stderr

    with np.load(source) as original, np.load(output) as fit:
        error = np.angle(np.exp(1j * (fit["phase"] - original["reference_phase"])))
        assert error.shape == (80, 120)
        assert fit["valid"].all()
        assert np.sqrt(np.mean(error**2)) < 0.016
        assert np.isfinite(fit["phase_std"]).all()


def test_malformed_input_strictly_preserves_existing_output(tmp_path):
    source = tmp_path / "damaged.npz"
    target = tmp_path / "existing.npz"
    source.write_bytes(b"PK\x03\x04")
    target.write_bytes(b"keep this")
    result = _run("fit", source, target)

    assert result.returncode == 2
    assert target.read_bytes() == b"keep this"


def test_cli_refuses_to_overwrite_input(tmp_path):
    path = tmp_path / "frames.npz"
    result = _run("demo", path)
    assert result.returncode == 0, result.stderr
    before = path.read_bytes()

    result = _run("fit", path, path)

    assert result.returncode == 2
    assert "different from the input" in result.stderr
    assert path.read_bytes() == before
