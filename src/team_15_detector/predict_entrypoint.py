from __future__ import annotations

import importlib.util
from collections.abc import Callable
from pathlib import Path


def main() -> None:
    """Run the repository-root predict.py CLI from the package console script."""
    root_predict = _find_root_predict(Path.cwd())
    predict_main = _load_root_main(root_predict)
    predict_main()


def _find_root_predict(start: Path) -> Path:
    for candidate_dir in [start, *start.parents]:
        candidate = candidate_dir / "predict.py"
        if candidate.exists():
            return candidate
    raise FileNotFoundError("could not find repository-root predict.py from current working directory")


def _load_root_main(path: Path) -> Callable[[], None]:
    spec = importlib.util.spec_from_file_location("team_15_detector_root_predict", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load predict.py from {path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    main_func = getattr(module, "main", None)
    if not callable(main_func):
        raise AttributeError(f"{path} does not define a callable main()")
    return main_func
