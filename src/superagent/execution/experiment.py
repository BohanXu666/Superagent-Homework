"""One isolated Python worker per experiment; outer evaluator retains all held-out labels."""
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import joblib

from superagent.execution.guard import check_source
from superagent.util import dump


def installed_packages():
    result = {}
    for name in ["numpy", "pandas", "scikit-learn", "scipy", "catboost", "lightgbm", "xgboost", "Pillow"]:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return result


class ExperimentRunner:
    def __init__(self, timeout=180, runtime_root=None):
        self.timeout = timeout
        self.runtime_root = Path(runtime_root) if runtime_root else Path(__file__).resolve().parents[2]

    def run(self, folder, code, X_train, y_train, X_predict, task_spec, seed, *, predict_only=False):
        folder = Path(folder).resolve()
        folder.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        try:
            check_source(code)
            (folder / "solution.py").write_text(code, encoding="utf-8")
            joblib.dump({"X_train": X_train, "y_train": y_train, "X_predict": X_predict,
                         "task_spec": task_spec, "seed": seed}, folder / "input.joblib")
            # Credential-free environment, two CPU threads, no project directory on cwd.
            keep = {"SYSTEMROOT", "WINDIR", "PATH", "COMSPEC", "PATHEXT", "LANG"}
            env = {k: v for k, v in os.environ.items() if k.upper() in keep}
            env.update({"PYTHONPATH": str(self.runtime_root),
                        "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUTF8": "1",
                        "TEMP": str(folder), "TMP": str(folder),
                        "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"})
            with (folder / "stdout.log").open("w", encoding="utf-8") as out, (folder / "stderr.log").open("w", encoding="utf-8") as err:
                process = subprocess.Popen([sys.executable, "-m", "superagent.execution.worker", str(folder), "predict" if predict_only else "fit"],
                                           cwd=folder, env=env, stdout=out, stderr=err)
                try:
                    process.wait(timeout=self.timeout)
                except subprocess.TimeoutExpired:
                    if os.name == "nt":
                        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True)
                    else:
                        process.kill()
                    process.wait()
                    raise TimeoutError(f"Experiment exceeded {self.timeout}s")
            if process.returncode:
                raise RuntimeError((folder / "stderr.log").read_text(encoding="utf-8")[-5000:])
            predictions = json.loads((folder / "predictions.json").read_text(encoding="utf-8"))
            result = {"status": "success", "predictions": predictions}
        except Exception as exc:
            result = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
        result["runtime_seconds"] = round(time.monotonic() - started, 3)
        dump(folder / "execution.json", {k: v for k, v in result.items() if k != "predictions"})
        return result
