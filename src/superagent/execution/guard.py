"""Defense against accidental leakage; not a security boundary for hostile native code."""
import ast
import hashlib
import os
from pathlib import Path
import sys


def check_source(code):
    tree = ast.parse(code)
    allowed = {"numpy", "pandas", "sklearn", "scipy", "math", "re", "collections", "itertools",
               "functools", "typing", "statistics", "catboost", "lightgbm", "xgboost"}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [x.name for x in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for name in names:
                if name not in {"superagent.models", "superagent.contracts"} and name.split(".")[0] not in allowed:
                    raise ValueError(f"Candidate import is not permitted: {name}")
        if isinstance(node, ast.Name) and node.id in {"open", "exec", "eval", "compile", "__import__", "breakpoint", "globals", "locals", "getattr", "setattr"}:
            raise ValueError(f"Candidate dynamic access is not permitted: {node.id}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise ValueError("Candidate dunder attribute access is not permitted")
    if not any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == "fit" for n in tree.body):
        raise ValueError("Candidate must define fit(X_train, y_train, task_spec, seed)")
    return hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()


def install_guard(workspace):
    root = Path(workspace).resolve()
    # Interpreter libraries are readable; only this candidate's workspace is writable.
    readable = [root, Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve(), Path(__file__).resolve().parents[2]]
    readable.extend(Path(p).resolve() for p in sys.path if p and "site-packages" in p)

    def inside(path, roots):
        return any(path == r or r in path.parents for r in roots)

    def audit(event, args):
        if event in {"socket.connect", "socket.bind", "socket.getaddrinfo", "os.system", "os.fork", "os.posix_spawn"} or event.startswith("subprocess."):
            raise PermissionError(f"Candidate operation blocked: {event}")
        if event == "open" and not isinstance(args[0], int):
            path = Path(os.fsdecode(args[0])).resolve()
            mode, flags = args[1], args[2]
            writing = bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)) if isinstance(flags, int) else bool(mode and any(m in mode for m in "wax+"))
            if path.name.startswith(".env") or not inside(path, [root] if writing else readable):
                raise PermissionError("Candidate file access outside permitted roots")
        if event in {"os.listdir", "os.scandir"}:
            if args and args[0] is not None and not isinstance(args[0], int) and not inside(Path(args[0]).resolve(), readable):
                raise PermissionError("Candidate directory access blocked")
        if event in {"os.remove", "os.rmdir", "os.mkdir", "os.rename"}:
            paths = args[:2] if event == "os.rename" else args[:1]
            if any(not inside(Path(p).resolve(), [root]) for p in paths):
                raise PermissionError("Candidate mutation outside workspace")

    sys.addaudithook(audit)
