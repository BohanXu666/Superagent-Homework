"""Timed subprocess runner for candidate classifiers."""
import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from superagent.contracts import CandidateExecutionResult, DevelopmentData
from superagent.execution.dependencies import (
    INSTALL_TIMEOUT_SECONDS,
    OptionalDependencyInstaller,
    find_missing_module,
)


_IMAGE_SUFFIXES = {".bmp", ".gif", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}

_WORKER = r"""
import importlib.util, json, os, pickle, sys, traceback
from pathlib import Path
xfile, solution, outfile = map(Path, sys.argv[1:4])
_DEPENDENCY_ROOTS = tuple(Path(value).resolve() for value in json.loads(sys.argv[4]))
_RESOURCE_ROOTS = tuple(Path(value).resolve() for value in json.loads(sys.argv[5]))

_ALLOWED_ROOTS = tuple(Path(value).resolve() for value in (Path.cwd(), sys.prefix, sys.base_prefix)) + _DEPENDENCY_ROOTS + _RESOURCE_ROOTS
_WORKSPACE_ROOT = Path.cwd().resolve()
_CPU_QUOTA_PATHS = {Path(value) for value in (
    "/sys/fs/cgroup/cpu.max",
    "/sys/fs/cgroup/cpu/cpu.cfs_quota_us",
    "/sys/fs/cgroup/cpu/cpu.cfs_period_us",
)}

def _is_allowed_path(value):
    if not isinstance(value, (str, bytes, os.PathLike)):
        return True
    try:
        path = Path(value)
        if not path.is_absolute():
            path = Path.cwd() / path
        resolved = path.resolve(strict=False)
        return resolved in _CPU_QUOTA_PATHS or any(
            resolved.is_relative_to(root) for root in _ALLOWED_ROOTS
        )
    except (OSError, TypeError, ValueError):
        return False

def _is_workspace_path(value):
    if not _is_allowed_path(value):
        return False
    try:
        path = Path(value)
        if not path.is_absolute():
            path = Path.cwd() / path
        return path.resolve(strict=False).is_relative_to(_WORKSPACE_ROOT)
    except (OSError, TypeError, ValueError):
        return False

def _is_workspace_mutation_path(value):
    return isinstance(value, (str, bytes, os.PathLike)) and _is_workspace_path(value)

def _is_write_open(args):
    mode = args[1] if len(args) > 1 and isinstance(args[1], str) else ""
    flags = args[2] if len(args) > 2 and isinstance(args[2], int) else 0
    return any(marker in mode for marker in "wax+") or bool(
        flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)
    )

def _guard_filesystem(event, args):
    if event in {"subprocess.Popen", "os.system", "socket.connect"}:
        raise PermissionError(f"Candidate execution forbids {event}.")
    if event == "open":
        if not args or (not _is_allowed_path(args[0])) or (_is_write_open(args) and not _is_workspace_path(args[0])):
            raise PermissionError("Candidate execution may only access its temporary workspace and Python runtime.")
        if len(args) > 2 and args[1] is None and not os.path.isabs(args[0]):
            raise PermissionError("Candidate execution forbids relative low-level file access.")
    if event in {"os.remove", "os.rename", "os.mkdir", "os.rmdir", "os.chdir",
                 "os.mkfifo", "os.mknod"}:
        path_count = 2 if event == "os.rename" else 1
        dir_fd_indexes = {
            "os.remove": (1,), "os.rename": (2, 3), "os.mkdir": (2,),
            "os.rmdir": (1,), "os.mkfifo": (2,), "os.mknod": (3,),
        }.get(event, ())
        if any(index < len(args) and args[index] is not None for index in dir_fd_indexes):
            raise PermissionError("Candidate execution forbids directory-fd mutations.")
        if any(not _is_workspace_mutation_path(value) for value in args[:path_count]):
            raise PermissionError("Candidate execution may only modify its temporary workspace.")
    if event in {"os.truncate", "os.chmod", "os.chown", "os.utime", "os.chflags",
                 "os.setxattr", "os.removexattr"}:
        dir_fd_indexes = {"os.chmod": (2,), "os.chown": (3,), "os.utime": (3,)}.get(event, ())
        if any(index < len(args) and args[index] is not None for index in dir_fd_indexes):
            raise PermissionError("Candidate execution forbids directory-fd mutations.")
        if not args or not _is_workspace_mutation_path(args[0]):
            raise PermissionError("Candidate execution may only modify its temporary workspace.")
    if event in {"os.link", "os.symlink"}:
        dir_fd_indexes = (2, 3) if event == "os.link" else (2,)
        if any(index < len(args) and args[index] is not None for index in dir_fd_indexes):
            raise PermissionError("Candidate execution forbids directory-fd mutations.")
        if any(not _is_workspace_mutation_path(value) for value in args[:2]):
            raise PermissionError("Candidate execution may only modify its temporary workspace.")
    if event in {"os.listdir", "os.scandir"}:
        if args and not _is_allowed_path(args[0]):
            raise PermissionError("Candidate execution may only inspect its temporary workspace and Python runtime.")

try:
    with xfile.open("rb") as stream: data = pickle.load(stream)
    sys.addaudithook(_guard_filesystem)
    spec = importlib.util.spec_from_file_location("candidate_solution", solution)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    output = module.fit_predict(data["X_train"], data["y_train"], data["X_validation"], data["task_spec"])
    if isinstance(output, dict):
        labels, probabilities = output.get("labels"), output.get("probabilities")
    elif hasattr(output, "labels"):
        labels, probabilities = output.labels, getattr(output, "probabilities", None)
    else:
        raise TypeError("fit_predict must return PredictionOutput or a mapping with labels.")
    if labels is None:
        raise ValueError("PredictionOutput.labels is required.")
    if hasattr(labels, "tolist"): labels = labels.tolist()
    if probabilities is not None and hasattr(probabilities, "tolist"): probabilities = probabilities.tolist()
    if not isinstance(labels, (list, tuple)): labels = list(labels)
    expected = len(data["X_validation"])
    classes = data["task_spec"].get("class_labels", [])
    if not classes: raise ValueError("task_spec.class_labels is required.")
    if len(labels) != expected: raise ValueError(f"Expected {expected} labels, got {len(labels)}.")
    invalid = {str(value) for value in labels} - {str(value) for value in classes}
    if invalid: raise ValueError(f"Predictions contain labels outside class_labels: {sorted(invalid)[:10]}.")
    metric = data["task_spec"].get("metric", {})
    metric_name = metric.get("name", "accuracy") if isinstance(metric, dict) else str(metric)
    prediction_type = metric.get("prediction_input") if isinstance(metric, dict) else None
    needs_probabilities = prediction_type == "probabilities" or metric_name.lower().replace("-", "_") in {"roc_auc", "log_loss"}
    if needs_probabilities and probabilities is None:
        raise ValueError(f"Metric {metric_name!r} requires probabilities.")
    if probabilities is not None:
        if not isinstance(probabilities, (list, tuple)) or len(probabilities) != expected:
            raise ValueError("Probability matrix row count must match prediction rows.")
        if any(not isinstance(row, (list, tuple)) or len(row) != len(classes) for row in probabilities):
            raise ValueError("Probability matrix must have one column per class.")
    with outfile.open("w", encoding="utf-8") as stream:
        json.dump({"labels": labels, "probabilities": probabilities}, stream, default=lambda x: x.item())
except Exception:
    traceback.print_exc()
    raise
"""


def candidate_time_limit(config: dict[str, Any], resources: Any = None) -> int:
    base = int(config.get("candidate_timeout_seconds", 300))
    return max(base, int(config.get("pretrained_candidate_timeout_seconds", 1800))) if resources and config.get("search_strategy") == "adaptive" else base


def _candidate_environment(package_root: Path, dependency_roots: list[Path]) -> dict[str, str]:
    markers = ("API_KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL", "ACCESS_KEY")
    env = {
        key: value for key, value in os.environ.items()
        if not any(marker in key.upper() for marker in markers)
        and not key.upper().startswith(("PIP_", "UV_"))
        and key.upper() not in {"HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"}
    }
    env["PYTHONPATH"] = os.pathsep.join([str(package_root), *(str(path) for path in dependency_roots)])
    cache_root = package_root.parent / "cache"
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TORCH_FORCE_WEIGHTS_ONLY_LOAD="1",
               HF_HOME=str(cache_root / "huggingface"), TORCH_HOME=str(cache_root / "torch"))
    return env


def _relative(run_root: Path, artifact: Path) -> str:
    return artifact.resolve().relative_to(run_root.resolve()).as_posix()


def _copy_image_features(features: Any, asset_root: Path) -> Any:
    """Replace local image paths with neutral paths inside the candidate workspace."""
    if not hasattr(features, "columns") or not hasattr(features, "copy"):
        return features
    copied = features.copy(deep=True)
    asset_root.mkdir(parents=True, exist_ok=True)
    for column_index, column in enumerate(copied.columns):
        values = copied[column].tolist()
        if not any(isinstance(value, str) and Path(value).suffix.lower() in _IMAGE_SUFFIXES
                   for value in values):
            continue
        for row_index, value in enumerate(values):
            if not isinstance(value, str):
                continue
            source = Path(value)
            if not source.is_file() or source.suffix.lower() not in _IMAGE_SUFFIXES:
                continue
            target = asset_root / f"asset_{column_index}_{row_index}{source.suffix.lower()}"
            shutil.copyfile(source, target)
            copied.iat[row_index, column_index] = str(target)
    return copied


class CandidateRunner:
    def __init__(self, timeout_seconds: int = 300) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")
        self.timeout_seconds = timeout_seconds

    def run(self, candidate_id: str, solution_path: str | Path, run_directory: str | Path,
            data: DevelopmentData, task_spec: dict[str, Any]) -> CandidateExecutionResult:
        run_root = Path(run_directory).resolve()
        folder = run_root / "candidates" / candidate_id
        return self._run(
            candidate_id, solution_path, run_root, folder,
            data.train.features, data.train.labels, data.validation.features, task_spec,
            "predictions.json",
        )

    def run_final(self, solution_path: str | Path, run_directory: str | Path,
                  train_features: Any, train_labels: Any, test_features: Any,
                  task_spec: dict[str, Any]) -> CandidateExecutionResult:
        run_root = Path(run_directory).resolve()
        folder = run_root / "final"
        return self._run(
            "final", solution_path, run_root, folder,
            train_features, train_labels, test_features, task_spec, "test_predictions.json",
        )

    def _run(self, candidate_id: str, solution_path: str | Path, run_root: Path, folder: Path,
             train_features: Any, train_labels: Any, predict_features: Any,
             task_spec: dict[str, Any], output_name: str) -> CandidateExecutionResult:
        started = time.monotonic()
        folder.mkdir(parents=True, exist_ok=True)
        source, saved = Path(solution_path).resolve(), folder / "solution.py"
        if source != saved.resolve():
            shutil.copyfile(source, saved)
        prediction_path = folder / output_name
        allowed_fields = ("task_description", "problem_type", "modality", "class_labels", "metric")
        safe_task_spec = {key: task_spec[key] for key in allowed_fields if key in task_spec}
        model_root = (run_root / "resources" / "models").resolve()
        safe_resources: dict[str, str] = {}
        resource_roots: list[Path] = []
        resources = task_spec.get("resources", {})
        if not isinstance(resources, dict):
            raise ValueError("task_spec.resources must be a mapping of aliases to run-local model directories.")
        for alias, path_value in resources.items():
            if not isinstance(alias, str) or not alias or any(
                char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-" for char in alias
            ):
                raise ValueError("task_spec.resources contains an invalid alias.")
            path = Path(path_value)
            resolved = (path if path.is_absolute() else run_root / path).resolve()
            if not resolved.is_relative_to(model_root) or not resolved.is_dir():
                raise ValueError("Model resources must point to existing directories under this run's resources/models.")
            safe_resources[alias] = str(resolved)
            resource_roots.append(resolved)
        if safe_resources:
            safe_task_spec["resources"] = safe_resources
        if "class_labels" not in safe_task_spec or "metric" not in safe_task_spec:
            raise ValueError("task_spec must include class_labels and metric.")
        status, error = "success", None
        dependency_install: dict[str, Any] | None = None
        dependency_install_seconds = 0.0
        attempts: list[dict[str, Any]] = []
        candidate_runtime = 0.0
        installer = OptionalDependencyInstaller(run_root)
        with tempfile.TemporaryDirectory(prefix="superagent_candidate_") as workspace:
            workspace_path = Path(workspace)
            package_root = workspace_path / "packages"
            source_root = Path(__file__).resolve().parents[2]
            shutil.copytree(source_root / "superagent", package_root / "superagent")
            sandbox_input = workspace_path / "execution_input.pkl"
            sandbox_solution = workspace_path / "solution.py"
            sandbox_prediction = workspace_path / output_name
            shutil.copyfile(saved, sandbox_solution)
            safe_train_features = _copy_image_features(
                train_features, workspace_path / "assets" / "train"
            )
            safe_predict_features = _copy_image_features(
                predict_features, workspace_path / "assets" / "predict"
            )
            labels = train_labels.to_numpy() if hasattr(train_labels, "to_numpy") else train_labels
            with sandbox_input.open("wb") as stream:
                pickle.dump({"X_train": safe_train_features, "y_train": labels,
                             "X_validation": safe_predict_features, "task_spec": safe_task_spec}, stream)
            dependency_roots = installer.installed_paths()

            def execute_attempt(attempt_number: int) -> tuple[str, str, str | None, float]:
                remaining = self.timeout_seconds - (time.monotonic() - started)
                attempt_stdout = folder / f"stdout.attempt_{attempt_number}.log"
                attempt_stderr = folder / f"stderr.attempt_{attempt_number}.log"
                if remaining <= 0:
                    attempt_error = f"Candidate exceeded {self.timeout_seconds} seconds."
                    attempt_stdout.write_text("", encoding="utf-8")
                    attempt_stderr.write_text("", encoding="utf-8")
                    attempts.append({
                        "attempt": attempt_number,
                        "status": "timeout",
                        "runtime_seconds": 0.0,
                        "stdout_path": _relative(run_root, attempt_stdout),
                        "stderr_path": _relative(run_root, attempt_stderr),
                        "error_summary": attempt_error,
                    })
                    return "timeout", "", attempt_error, 0.0
                attempt_started = time.monotonic()
                try:
                    proc = subprocess.run(
                        [sys.executable, "-c", _WORKER, str(sandbox_input),
                         str(sandbox_solution), str(sandbox_prediction),
                         json.dumps([str(path) for path in dependency_roots]),
                         json.dumps([str(path) for path in resource_roots])],
                        cwd=workspace_path, capture_output=True, text=True, timeout=remaining,
                        env=_candidate_environment(package_root, dependency_roots),
                    )
                    stdout, stderr = proc.stdout, proc.stderr
                    attempt_status = "success" if proc.returncode == 0 else "error"
                    attempt_error = None if proc.returncode == 0 else (
                        stderr[-4000:] or f"Exit code {proc.returncode}."
                    )
                except subprocess.TimeoutExpired as exc:
                    stdout = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
                    stderr = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
                    attempt_status = "timeout"
                    attempt_error = f"Candidate exceeded {self.timeout_seconds} seconds."
                elapsed = round(time.monotonic() - attempt_started, 4)
                attempt_stdout.write_text(stdout, encoding="utf-8")
                attempt_stderr.write_text(stderr, encoding="utf-8")
                attempt_record = {
                    "attempt": attempt_number,
                    "status": attempt_status,
                    "runtime_seconds": elapsed,
                    "stdout_path": _relative(run_root, attempt_stdout),
                    "stderr_path": _relative(run_root, attempt_stderr),
                    "error_summary": attempt_error,
                }
                attempts.append(attempt_record)
                return attempt_status, stderr, attempt_error, elapsed

            status, stderr, error, elapsed = execute_attempt(1)
            candidate_runtime += elapsed
            missing_module = find_missing_module(stderr) if status == "error" else None
            if missing_module:
                remaining = self.timeout_seconds - (time.monotonic() - started)
                install_budget = min(INSTALL_TIMEOUT_SECONDS, max(0.0, remaining))
                install_started = time.monotonic()
                dependency_install = installer.install(missing_module, install_budget)
                dependency_install_seconds = round(time.monotonic() - install_started, 4)
                dependency_install["duration_seconds"] = dependency_install_seconds
                if dependency_install.get("status") == "installed":
                    dependency_roots = installer.installed_paths()
                    status, stderr, error, elapsed = execute_attempt(2)
                    candidate_runtime += elapsed
                elif dependency_install.get("status") == "not_allowed":
                    error = (
                        f"Missing Python module {missing_module!r}; it is not in the approved "
                        "automatic-install list."
                    )
                elif dependency_install.get("status") == "time_budget_exhausted":
                    error = f"Missing Python module {missing_module!r}; no runtime remained to install it."
                elif dependency_install.get("status") in {"already_installed", "previous_install_failed"}:
                    error = (
                        f"Missing Python module {missing_module!r}; its approved package was already "
                        "attempted in this run and remains unavailable."
                    )
                else:
                    error = (
                        f"Missing Python module {missing_module!r}; automatic installation "
                        f"failed ({dependency_install.get('status')}, "
                        f"{dependency_install.get('error_kind') or 'no additional detail'})."
                    )

            if status == "success" and not sandbox_prediction.is_file():
                status, error = "error", "Candidate exited without writing predictions."
            elif status == "success":
                shutil.copyfile(sandbox_prediction, prediction_path)
        result = CandidateExecutionResult(
            candidate_id, status, round(candidate_runtime, 4),
            _relative(run_root, prediction_path) if status == "success" else None,
            attempts[-1]["stdout_path"], attempts[-1]["stderr_path"],
            error, dependency_install_seconds, dependency_install, attempts)
        (folder / "execution.json").write_text(json.dumps(result.__dict__, indent=2), encoding="utf-8")
        return result
