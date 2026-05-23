from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

_EPS = 1e-7


class CalibrationError(ValueError):
    """Raised when calibration data is malformed or fitting fails."""


@dataclass(frozen=True)
class CalibrationArtifact:
    temperature: float
    n_samples: int
    ece_before: float
    ece_after: float
    fit_method: str
    bounds: tuple[float, float]

    def to_dict(self) -> dict:
        return asdict(self)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def inverse_sigmoid(p: np.ndarray) -> np.ndarray:
    """Convert sigmoid-activated probabilities back to logits.

    Clamps inputs to (eps, 1-eps) to avoid log(0).
    """
    p = np.clip(p, _EPS, 1.0 - _EPS)
    return np.log(p / (1.0 - p))


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Apply sigmoid temperature scaling: p' = sigmoid(logits / T)."""
    if temperature <= 0:
        raise CalibrationError(f"temperature must be positive, got {temperature}")
    return sigmoid(logits / temperature)


def bce_loss(logits: np.ndarray, targets: np.ndarray, temperature: float) -> float:
    """Binary cross-entropy of sigmoid(logits / T) vs targets, averaged."""
    p = apply_temperature(logits, temperature)
    p = np.clip(p, _EPS, 1.0 - _EPS)
    return float(-np.mean(targets * np.log(p) + (1.0 - targets) * np.log(1.0 - p)))


def expected_calibration_error(probs: np.ndarray, targets: np.ndarray, n_bins: int = 10) -> float:
    """Standard ECE: bin predictions by confidence, sum |accuracy - confidence| weighted by bin size.

    For binary calibration the "accuracy" of a bin is the mean target in that bin.
    """
    if len(probs) == 0:
        return 0.0
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total = len(probs)
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        if hi == bin_edges[-1]:
            in_bin = (probs >= lo) & (probs <= hi)
        else:
            in_bin = (probs >= lo) & (probs < hi)
        bin_count = int(in_bin.sum())
        if bin_count == 0:
            continue
        mean_prob = float(probs[in_bin].mean())
        mean_target = float(targets[in_bin].mean())
        ece += (bin_count / total) * abs(mean_prob - mean_target)
    return float(ece)


def fit_temperature(
    logits: np.ndarray,
    targets: np.ndarray,
    *,
    bounds: tuple[float, float] = (0.1, 10.0),
    method: str = "bounded",
) -> float:
    """Find T minimizing BCE(sigmoid(logits / T), targets) on the given samples."""
    if logits.shape != targets.shape:
        raise CalibrationError(f"logits and targets shape mismatch: {logits.shape} vs {targets.shape}")
    if logits.size == 0:
        raise CalibrationError("cannot fit temperature on empty data")

    def objective(t: float) -> float:
        return bce_loss(logits, targets, float(t))

    result = minimize_scalar(objective, bounds=bounds, method=method)
    if not result.success:
        raise CalibrationError(f"temperature optimization failed: {result.message}")
    return float(result.x)


def calibrate_from_arrays(
    logits: np.ndarray,
    targets: np.ndarray,
    *,
    bounds: tuple[float, float] = (0.1, 10.0),
    n_bins: int = 10,
) -> CalibrationArtifact:
    probs_before = sigmoid(logits)
    ece_before = expected_calibration_error(probs_before, targets, n_bins=n_bins)

    temperature = fit_temperature(logits, targets, bounds=bounds)

    probs_after = apply_temperature(logits, temperature)
    ece_after = expected_calibration_error(probs_after, targets, n_bins=n_bins)

    return CalibrationArtifact(
        temperature=temperature,
        n_samples=int(logits.size),
        ece_before=ece_before,
        ece_after=ece_after,
        fit_method="scipy.minimize_scalar.bounded",
        bounds=bounds,
    )


def load_calibration_data(path: Path | str) -> tuple[np.ndarray, np.ndarray]:
    """Load (logits, targets) arrays from a .npz produced by collect_calibration_data."""
    data = np.load(Path(path))
    if "logits" not in data or "targets" not in data:
        raise CalibrationError(f"{path} must contain 'logits' and 'targets' arrays")
    return data["logits"], data["targets"]


def save_artifact(artifact: CalibrationArtifact, path: Path | str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(artifact.to_dict(), indent=2) + "\n", encoding="utf-8")


def load_artifact(path: Path | str) -> CalibrationArtifact:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return CalibrationArtifact(
        temperature=float(raw["temperature"]),
        n_samples=int(raw["n_samples"]),
        ece_before=float(raw["ece_before"]),
        ece_after=float(raw["ece_after"]),
        fit_method=str(raw["fit_method"]),
        bounds=tuple(raw["bounds"]),  # type: ignore[arg-type]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit a sigmoid temperature scalar to calibrate YOLO confidence scores")
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Path to .npz with 'logits' and 'targets' arrays (from collect_calibration_data)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("runs/calibration/temperature.json"),
    )
    parser.add_argument("--bins", type=int, default=10, help="ECE bin count")
    parser.add_argument("--t-min", type=float, default=0.1)
    parser.add_argument("--t-max", type=float, default=10.0)
    args = parser.parse_args()

    logits, targets = load_calibration_data(args.data)
    artifact = calibrate_from_arrays(logits, targets, bounds=(args.t_min, args.t_max), n_bins=args.bins)
    save_artifact(artifact, args.output)
    print(json.dumps(artifact.to_dict(), indent=2))


if __name__ == "__main__":
    main()
