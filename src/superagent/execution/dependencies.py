"""Install approved optional packages into a run-local import directory."""
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid
from typing import Any

import yaml


DEFAULT_CATALOG_PATH = Path(__file__).resolve().parents[3] / "configs" / "optional_dependencies.yaml"
INSTALL_TIMEOUT_SECONDS = 120
_SECRET_MARKERS = ("API_KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL", "ACCESS_KEY")
def load_optional_dependencies(catalog_path: str | Path | None = None) -> dict[str, dict[str, str]]:
    path = Path(catalog_path) if catalog_path else DEFAULT_CATALOG_PATH
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    packages = raw.get("packages", {})
    if not isinstance(packages, dict):
        raise ValueError("Optional dependency catalog must contain a packages mapping.")
    catalog: dict[str, dict[str, str]] = {}
    for module, item in packages.items():
        if not isinstance(item, dict) or not item.get("distribution") or not item.get("version"):
            raise ValueError(f"Optional dependency entry for {module!r} needs distribution and version.")
        catalog[str(module).split(".", 1)[0]] = {
            "distribution": str(item["distribution"]),
            "version": str(item["version"]),
        }
    return catalog


def find_missing_module(stderr: str) -> str | None:
    match = re.search(r"No module named ['\"]([^'\"]+)['\"]", stderr)
    return match.group(1).split(".", 1)[0] if match else None


class OptionalDependencyInstaller:
    def __init__(self, run_directory: str | Path,
                 catalog_path: str | Path | None = None) -> None:
        self.run_directory = Path(run_directory).resolve()
        self.root = self.run_directory / "candidate_dependencies"
        self.catalog = load_optional_dependencies(catalog_path)
        self.log_path = self.run_directory / "logs" / "dependency_installs.jsonl"

    def installed_paths(self) -> list[Path]:
        records = self._records()
        paths: list[Path] = []
        for record in records:
            if record.get("status") != "installed" or not record.get("path"):
                continue
            path = (self.run_directory / record["path"]).resolve()
            if path.is_dir() and path not in paths:
                paths.append(path)
        return paths

    def install(self, module: str, timeout_seconds: float) -> dict[str, Any]:
        module = module.split(".", 1)[0]
        package = self.catalog.get(module)
        if package is None:
            return {"module": module, "status": "not_allowed"}

        previous = [record for record in self._records() if record.get("module") == module]
        if previous:
            latest = previous[-1]
            if latest.get("status") == "installed" and latest.get("path"):
                path = self.run_directory / latest["path"]
                if path.is_dir():
                    return {**latest, "status": "already_installed"}
            if latest.get("status") != "installed":
                return {**latest, "status": "previous_install_failed"}

        if timeout_seconds <= 0:
            return {"module": module, **package, "status": "time_budget_exhausted"}

        self.root.mkdir(parents=True, exist_ok=True)
        constraints_path = self.root / "base_constraints.txt"
        if not constraints_path.exists():
            constraints_path.write_text(self._base_constraints(), encoding="utf-8")

        relative_target = Path("candidate_dependencies") / "packages" / (
            f"{module}-{package['version']}-{uuid.uuid4().hex[:8]}"
        )
        target = self.run_directory / relative_target
        target.parent.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
            "--no-input", "--target", str(target), "--constraint", str(constraints_path),
            f"{package['distribution']}=={package['version']}",
        ]
        environment = {
            key: value for key, value in os.environ.items()
            if not any(marker in key.upper() for marker in _SECRET_MARKERS)
        }
        started = time.monotonic()
        status, exit_code, error_kind = "installed", None, None
        try:
            result = subprocess.run(
                command, capture_output=True, text=True, timeout=timeout_seconds,
                env=environment,
            )
            exit_code = result.returncode
            if result.returncode:
                status, error_kind = "install_failed", _classify_pip_error(
                    result.stdout + "\n" + result.stderr
                )
        except subprocess.TimeoutExpired:
            status, error_kind = "install_timeout", "timeout"
        except OSError:
            status, error_kind = "install_failed", "pip_unavailable"

        elapsed = round(time.monotonic() - started, 4)
        installed_distributions = self._installed_distributions(target) if status == "installed" else []
        record: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "module": module,
            "distribution": package["distribution"],
            "requested_version": package["version"],
            "status": status,
            "duration_seconds": elapsed,
            "exit_code": exit_code,
            "error_kind": error_kind,
            "path": relative_target.as_posix() if status == "installed" else None,
            "installed_distributions": installed_distributions,
        }
        self._append(record)
        return record

    def _records(self) -> list[dict[str, Any]]:
        if not self.log_path.is_file():
            return []
        return [json.loads(line) for line in self.log_path.read_text(encoding="utf-8").splitlines()
                if line.strip()]

    def _append(self, record: dict[str, Any]) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    @staticmethod
    def _base_constraints() -> str:
        installed: dict[str, str] = {}
        for distribution in importlib.metadata.distributions():
            name = distribution.metadata.get("Name")
            version = distribution.version
            if name and version:
                normalized = re.sub(r"[-_.]+", "-", name).lower()
                installed[normalized] = version
        return "".join(f"{name}=={version}\n" for name, version in sorted(installed.items()))

    @staticmethod
    def _installed_distributions(path: Path) -> list[dict[str, str]]:
        items = []
        for distribution in importlib.metadata.distributions(path=[str(path)]):
            name = distribution.metadata.get("Name")
            if name:
                items.append({"name": name, "version": distribution.version})
        return sorted(items, key=lambda item: item["name"].lower())


def _classify_pip_error(output: str) -> str:
    lowered = output.lower()
    if "resolutionimpossible" in lowered or "dependency conflict" in lowered:
        return "dependency_conflict"
    if "could not find a version" in lowered or "no matching distribution" in lowered:
        return "no_compatible_distribution"
    if any(text in lowered for text in ("connection error", "name or service not known",
                                         "temporary failure in name resolution", "timed out")):
        return "package_index_unreachable"
    return "pip_error"
