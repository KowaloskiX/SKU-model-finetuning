from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

SOURCE_INCLUDE_PATTERNS = [
    "src/**",
    "scripts/**",
    "predict.py",
    "pyproject.toml",
    "uv.lock",
    "taxonomy.json",
    "download_data.sh",
    "checksums.sha256",
    "test_images.json",
]
DOWNLOAD_EXCLUDE_PATTERNS = [
    "**/.DS_Store",
    "**/__MACOSX/**",
    "**/.ipynb_checkpoints/**",
]
DEFAULT_TORCH_INDEX_URL = "https://download.pytorch.org/whl/cu128"
DEFAULT_TORCH_VERSION = "2.7.1"
DEFAULT_TORCHVISION_VERSION = "0.22.1"


def main() -> None:
    args = parse_args()

    if not args.results_repo or not args.data_repo or not args.source_repo:
        raise ValueError(
            "--results-repo, --data-repo, and --source-repo must be provided via arguments or the "
            "HF_DATASET_REPO environment variable."
        )

    run_name = args.run_name or f"{Path(args.model).stem}-hf-{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}"

    ensure_hf_token()
    ensure_hf_cli()
    prepare_workdir(args.workdir)
    ensure_source(args)
    os.chdir(args.workdir)
    sync_dependencies()
    install_cuda_torch(args)
    install_headless_opencv()
    check_cuda(args)
    ensure_data(args)
    prepare_yolo_dataset(args)
    validate_yolo_dataset(args)
    train_detector(args, run_name)
    write_job_summary(args, run_name)
    upload_run(args, run_name)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Hackology YOLO training inside a private Hugging Face Job")

    default_repo = os.environ.get("HF_DATASET_REPO")
    parser.add_argument(
        "--results-repo",
        default=default_repo,
        help="Private HF dataset repo for uploaded training artifacts (defaults to HF_DATASET_REPO env var).",
    )
    parser.add_argument(
        "--data-repo",
        default=default_repo,
        help="Private HF dataset repo containing optional data/ upload (defaults to HF_DATASET_REPO env var).",
    )
    parser.add_argument(
        "--source-repo",
        default=default_repo,
        help="Private HF dataset repo containing the source snapshot (defaults to HF_DATASET_REPO env var).",
    )
    parser.add_argument(
        "--source-source",
        choices=("auto", "hf-dataset", "existing"),
        default="auto",
        help="How the job obtains source files before training",
    )
    parser.add_argument(
        "--workdir",
        type=Path,
        default=Path(os.environ.get("HF_JOB_WORKDIR", "/tmp/team-15-detector")),
        help="Writable job workdir where source and data are downloaded",
    )
    parser.add_argument("--data-prefix", default="data", help="Path prefix in the HF dataset repo for data downloads")
    parser.add_argument(
        "--data-source",
        choices=("auto", "hf-dataset", "download-script", "existing"),
        default="auto",
        help="How the job obtains data before training",
    )
    parser.add_argument("--upload-prefix", default="runs", help="Path prefix in the HF dataset repo for uploaded runs")
    parser.add_argument("--annotations", type=Path, default=Path("data/train/annotations.json"))
    parser.add_argument("--images", type=Path, default=Path("data/train/images"))
    parser.add_argument("--taxonomy", type=Path, default=Path("taxonomy.json"))
    parser.add_argument("--yolo-output", type=Path, default=Path("data/yolo"))
    parser.add_argument("--train-ratio", type=float, default=0.85)
    parser.add_argument(
        "--include-source",
        action="append",
        default=[],
        help="Only include images from this source_dataset when preparing YOLO data. Repeat for multiple sources.",
    )
    parser.add_argument(
        "--exclude-source",
        action="append",
        default=[],
        help="Exclude images from this source_dataset when preparing YOLO data. Repeat for multiple sources.",
    )
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=parse_batch_value, default=16)
    parser.add_argument("--device", default="0", help="Ultralytics device. HF Jobs should normally use CUDA device 0.")
    parser.add_argument(
        "--torch-index-url",
        default=os.environ.get("TORCH_INDEX_URL", DEFAULT_TORCH_INDEX_URL),
        help="PyTorch wheel index URL used inside HF Jobs. Defaults to CUDA 12.8 wheels.",
    )
    parser.add_argument(
        "--torch-version",
        default=os.environ.get("TORCH_VERSION", DEFAULT_TORCH_VERSION),
        help="Torch version installed after uv sync to match the HF CUDA driver.",
    )
    parser.add_argument(
        "--torchvision-version",
        default=os.environ.get("TORCHVISION_VERSION", DEFAULT_TORCHVISION_VERSION),
        help="Torchvision version installed after uv sync to match torch.",
    )
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Allow training to continue if CUDA is not visible. By default HF jobs fail fast instead of training on CPU.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--run-name", default=None, help="Ultralytics run name and HF artifact folder name")
    parser.add_argument("--project", type=Path, default=Path("runs/train"))
    parser.add_argument(
        "--exist-ok", action="store_true", help="Allow overwriting/reusing an existing Ultralytics run directory"
    )
    parser.add_argument("--skip-upload", action="store_true", help="Train without uploading artifacts, useful for debugging")
    return parser.parse_args()


def ensure_hf_token() -> None:
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError("HF_TOKEN environment variable is required; launch the job with `--secrets HF_TOKEN`")


def parse_batch_value(value: str) -> int | float:
    parsed = float(value)
    if parsed.is_integer():
        return int(parsed)
    return parsed


def ensure_hf_cli() -> None:
    if shutil.which("hf"):
        return
    run([sys.executable, "-m", "pip", "install", "-U", "huggingface_hub"])


def prepare_workdir(workdir: Path) -> None:
    workdir.mkdir(parents=True, exist_ok=True)


def ensure_source(args: argparse.Namespace) -> None:
    if source_exists(args.workdir):
        print(f"Source already exists in {args.workdir}; skipping source download")
        return

    if args.source_source in {"auto", "hf-dataset"}:
        print(f"Downloading private source snapshot from {args.source_repo} into {args.workdir}")
        download_from_hf_dataset(
            repo=args.source_repo,
            local_dir=args.workdir,
            include_patterns=SOURCE_INCLUDE_PATTERNS,
            check=args.source_source == "hf-dataset",
        )
        if source_exists(args.workdir):
            return

    if args.source_source in {"auto", "existing"} and source_exists(Path.cwd()):
        print(f"Copying source from current directory into {args.workdir}")
        copy_source_snapshot(Path.cwd(), args.workdir)
        if source_exists(args.workdir):
            return

    raise FileNotFoundError(
        f"missing source files in {args.workdir}. Upload a private source snapshot to HF first, "
        "or run with --source-source existing from a full checkout."
    )


def source_exists(path: Path) -> bool:
    return (path / "pyproject.toml").exists() and (path / "uv.lock").exists() and (path / "src").is_dir()


def copy_source_snapshot(source_dir: Path, target_dir: Path) -> None:
    for pattern in SOURCE_INCLUDE_PATTERNS:
        for source_path in source_dir.glob(pattern):
            relative_path = source_path.relative_to(source_dir)
            target_path = target_dir / relative_path
            if source_path.is_dir():
                shutil.copytree(source_path, target_path, dirs_exist_ok=True)
            else:
                target_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source_path, target_path)


def sync_dependencies() -> None:
    run(["uv", "sync"])


def install_cuda_torch(args: argparse.Namespace) -> None:
    # The uv lock can resolve to newer CUDA wheels than the HF driver supports.
    # Install a CUDA 12.8 PyTorch build explicitly for HF A100/L4/A10G drivers.
    run(
        [
            "uv",
            "pip",
            "install",
            "--force-reinstall",
            "--index-url",
            args.torch_index_url,
            f"torch=={args.torch_version}",
            f"torchvision=={args.torchvision_version}",
        ]
    )


def install_headless_opencv() -> None:
    # The HF Jobs base image does not provide libGL.so.1, which opencv-python requires.
    # Ultralytics works with the headless wheel for training/inference in this environment.
    run(["uv", "pip", "uninstall", "opencv-python", "opencv-contrib-python"], check=False)
    run(["uv", "pip", "install", "opencv-python-headless"])


def check_cuda(args: argparse.Namespace) -> None:
    if shutil.which("nvidia-smi"):
        run(["nvidia-smi"], check=False)

    preflight_code = """
import json
import torch

diagnostics = {
    "torch": torch.__version__,
    "cuda_available": torch.cuda.is_available(),
    "cuda_device_count": torch.cuda.device_count(),
    "cuda_version": torch.version.cuda,
    "devices": [],
}

try:
    diagnostics["devices"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
except Exception as exc:
    diagnostics["device_name_error"] = repr(exc)

print(json.dumps(diagnostics, indent=2))
"""
    result = run(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            "-c",
            preflight_code,
        ],
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError("failed to run CUDA preflight; inspect the logs above")

    probe = subprocess.run(
        ["uv", "run", "--no-sync", "python", "-c", "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)"],
        text=True,
        check=False,
    )
    if probe.returncode != 0 and not args.allow_cpu:
        raise RuntimeError(
            "CUDA is not visible inside this HF Job. Use a GPU flavor, verify job stats show a GPU, "
            "or pass --allow-cpu only for debugging."
        )


def ensure_data(args: argparse.Namespace) -> None:
    if data_exists(args):
        print("Training data already exists locally; skipping data download")
        return

    if args.data_source in {"auto", "hf-dataset"}:
        print(f"Downloading private data prefix `{args.data_prefix}` from {args.data_repo}")
        download_from_hf_dataset(
            repo=args.data_repo,
            local_dir=Path.cwd(),
            include_patterns=[f"{args.data_prefix.rstrip('/')}/**"],
            check=args.data_source == "hf-dataset",
        )
        if data_exists(args):
            return

    if args.data_source in {"auto", "download-script"}:
        print("Running ./download_data.sh")
        run(["bash", "./download_data.sh"])
        if data_exists(args):
            return

    raise FileNotFoundError(
        f"missing training data: expected {args.annotations} and {args.images}. "
        "Use `--data-source hf-dataset` after uploading private data, or `--data-source download-script`."
    )


def data_exists(args: argparse.Namespace) -> bool:
    return args.annotations.exists() and args.images.is_dir()


def download_from_hf_dataset(
    *, repo: str, local_dir: Path, include_patterns: list[str], check: bool = True
) -> subprocess.CompletedProcess[str]:
    command = [
        "hf",
        "download",
        repo,
        "--repo-type",
        "dataset",
        "--local-dir",
        str(local_dir),
    ]
    for pattern in include_patterns:
        command.extend(["--include", pattern])
    for pattern in DOWNLOAD_EXCLUDE_PATTERNS:
        command.extend(["--exclude", pattern])
    return run(command, check=check)


def prepare_yolo_dataset(args: argparse.Namespace) -> None:
    command = [
        "uv",
        "run",
        "--no-sync",
        "prepare-yolo-dataset",
        "--annotations",
        str(args.annotations),
        "--images",
        str(args.images),
        "--taxonomy",
        str(args.taxonomy),
        "--output",
        str(args.yolo_output),
        "--train-ratio",
        str(args.train_ratio),
        "--seed",
        str(args.seed),
    ]
    for source in args.include_source:
        command.extend(["--include-source", source])
    for source in args.exclude_source:
        command.extend(["--exclude-source", source])
    run(command)


def validate_yolo_dataset(args: argparse.Namespace) -> None:
    code = f"""
import json
from pathlib import Path

from shelf_detector.training.yolo_dataset import validate_yolo_label_paths

summary = validate_yolo_label_paths(Path({str(args.yolo_output / "dataset.yaml")!r}))
print('YOLO label preflight:')
print(json.dumps(summary.to_json_dict(), indent=2))
"""
    run(["uv", "run", "--no-sync", "python", "-c", code])


def train_detector(args: argparse.Namespace, run_name: str) -> None:
    command = [
        "uv",
        "run",
        "--no-sync",
        "train-detector",
        "--data",
        str(args.yolo_output / "dataset.yaml"),
        "--model",
        args.model,
        "--epochs",
        str(args.epochs),
        "--imgsz",
        str(args.imgsz),
        "--batch",
        str(args.batch),
        "--device",
        args.device,
        "--project",
        str(args.project),
        "--name",
        run_name,
        "--seed",
        str(args.seed),
        "--workers",
        str(args.workers),
        "--patience",
        str(args.patience),
    ]
    if args.exist_ok:
        command.append("--exist-ok")
    run(command)


def write_job_summary(args: argparse.Namespace, run_name: str) -> None:
    run_dir = resolve_run_dir(args, run_name)
    summary = {
        "run_name": run_name,
        "results_repo": args.results_repo,
        "upload_prefix": args.upload_prefix,
        "uploaded_path": f"{args.upload_prefix}/{run_name}",
        "best_weights": str(run_dir / "weights" / "best.pt"),
        "last_weights": str(run_dir / "weights" / "last.pt"),
        "local_eval_expected": True,
        "created_at_utc": datetime.now(UTC).isoformat(),
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "hf_job_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def upload_run(args: argparse.Namespace, run_name: str) -> None:
    if args.skip_upload:
        print("Skipping HF upload because --skip-upload was set")
        return

    run_dir = resolve_run_dir(args, run_name)
    if not (run_dir / "weights" / "best.pt").exists():
        raise FileNotFoundError(f"training did not produce expected best weights: {run_dir / 'weights' / 'best.pt'}")

    remote_path = f"{args.upload_prefix.rstrip('/')}/{run_name}"
    run(["hf", "upload", args.results_repo, str(run_dir), remote_path, "--repo-type", "dataset"])
    print(f"Results uploaded: https://huggingface.co/datasets/{args.results_repo}/tree/main/{remote_path}")


def resolve_run_dir(args: argparse.Namespace, run_name: str) -> Path:
    expected_run_dir = args.project / run_name
    metadata_path = expected_run_dir / "train_metadata.json"
    if metadata_path.exists():
        return _run_dir_from_metadata(metadata_path)

    metadata_matches = sorted(Path("runs").glob(f"**/{run_name}/train_metadata.json"))
    if metadata_matches:
        return _run_dir_from_metadata(metadata_matches[-1])

    return expected_run_dir


def _run_dir_from_metadata(metadata_path: Path) -> Path:
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    save_dir = metadata.get("outputs", {}).get("save_dir")
    if save_dir:
        return Path(save_dir)
    return metadata_path.parent


def run(command: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    printable = " ".join(command)
    print(f"$ {printable}", flush=True)
    result = subprocess.run(command, text=True, check=False)
    if check and result.returncode != 0:
        raise subprocess.CalledProcessError(result.returncode, command)
    return result


if __name__ == "__main__":
    main()
