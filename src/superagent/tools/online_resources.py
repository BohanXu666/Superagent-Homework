"""Bounded, run-local research search and public pretrained-model access."""
import json
import re
import time
import uuid
from datetime import datetime, timezone
from html import unescape
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

_CROSSREF_URL = "https://api.crossref.org/works"
_HF_API_URL = "https://huggingface.co/api"
_HF_FILES_URL = "https://huggingface.co"
_WEIGHT_SUFFIXES = {".safetensors", ".onnx", ".tflite"}
_ALLOWED_SUFFIXES = _WEIGHT_SUFFIXES | {".json", ".txt", ".model", ".vocab", ".merges", ".tiktoken"}
_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
_SHA_RE = re.compile(r"^[0-9a-fA-F]{40,64}$")
_ALIAS_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-")


class ResourceToolError(Exception):
    """An expected request or resource-limit failure."""


class OnlineResourceTools:
    def __init__(self, run_directory: str | Path, config: dict[str, Any]) -> None:
        self.run_root = Path(run_directory).resolve()
        self.log_path = self.run_root / "logs" / "resource_events.jsonl"
        self.request_timeout = max(1, int(config.get("resource_timeout_seconds", 20)))
        self.download_timeout = max(1, int(config.get("model_download_timeout_seconds", 300)))
        self.max_requests = max(0, int(config.get("max_resource_requests_per_candidate", 2)))
        self.max_run_requests = max(0, int(config.get("max_resource_requests_per_run", 30)))
        self.max_downloads = max(0, int(config.get("max_model_downloads", 2)))
        self.max_bytes = max(0, int(config.get("max_model_download_bytes", 2 * 1024**3)))
        self.max_results = min(5, max(1, int(config.get("max_resource_search_results", 5))))
        self.downloaded_this_request = 0

    def limits_context(self) -> dict[str, int]:
        return {"max_requests_per_candidate": self.max_requests, "max_requests_per_run": self.max_run_requests,
                "max_search_results": self.max_results, "max_model_downloads": self.max_downloads,
                "max_model_download_bytes": self.max_bytes}

    def llm_context(self) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
        history, available = [], {}
        for event in self._events():
            if event.get("status") != "success":
                continue
            if event["kind"] in {"paper_search", "model_search"}:
                history.append({key: event.get(key) for key in ("event_id", "kind", "query", "results")})
            elif event["kind"] == "model_download":
                alias, relpath = event.get("alias"), event.get("resource_path")
                if alias and relpath and (self.run_root / relpath).is_dir():
                    available[alias] = {"path": relpath, "repo_id": event.get("repo_id"),
                                        "revision": event.get("resolved_revision"), "files": event.get("files", [])}
        return history[-8:], available

    def execute_requests(self, requests: list[dict[str, Any]], candidate_id: str) -> list[dict[str, Any]]:
        output = []
        for request in requests[:self.max_requests]:
            self.downloaded_this_request = 0
            event = {"event_id": f"resource_{uuid.uuid4().hex[:12]}", "candidate_id": candidate_id,
                     "timestamp": datetime.now(timezone.utc).isoformat(), "kind": request["kind"],
                     "request": request, "status": "pending"}
            try:
                if len(self._events()) >= self.max_run_requests:
                    raise ResourceToolError("Run resource-request limit reached.")
                if request["kind"] == "paper_search":
                    event.update(self._paper_search(request))
                elif request["kind"] == "model_search":
                    event.update(self._model_search(request))
                else:
                    event.update(self._download(request))
                event["status"] = "success"
            except Exception as exc:
                event["status"] = "failed"
                event["error_summary"] = str(exc) if isinstance(exc, ResourceToolError) else f"Request failed ({type(exc).__name__})."
                if request["kind"] == "model_download":
                    event["downloaded_bytes"] = self.downloaded_this_request
            self._append(event)
            output.append(event)
        return output

    def _paper_search(self, request: dict[str, Any]) -> dict[str, Any]:
        query = request["query"].strip()
        params = urlencode({"query.bibliographic": query, "rows": min(request["limit"], self.max_results),
                            "select": "DOI,title,author,published-print,published-online,issued,URL,abstract,container-title"})
        payload = self._json(f"{_CROSSREF_URL}?{params}", self.request_timeout)
        results = []
        for item in payload.get("message", {}).get("items", [])[:self.max_results]:
            title = self._clean((item.get("title") or [""])[0], 240)
            authors = [self._clean(" ".join(filter(None, (a.get("given"), a.get("family")))), 80)
                       for a in item.get("author", [])[:6]]
            date = item.get("published-print") or item.get("published-online") or item.get("issued") or {}
            parts = date.get("date-parts", [[]])
            doi = self._clean(item.get("DOI", ""), 100)
            abstract = re.sub(r"<[^>]*>", " ", unescape(item.get("abstract", "")))
            results.append({"title": title, "authors": [name for name in authors if name],
                            "year": parts[0][0] if parts and parts[0] else None,
                            "venue": self._clean((item.get("container-title") or [""])[0], 100),
                            "doi": doi, "url": f"https://doi.org/{doi}" if doi else "",
                            "abstract_excerpt": self._clean(abstract, 400)})
        return {"query": self._clean(query, 200), "results": results}

    def _model_search(self, request: dict[str, Any]) -> dict[str, Any]:
        params = urlencode({"search": request["query"], "limit": min(request["limit"], self.max_results),
                            "sort": "downloads", "direction": "-1"})
        payload = self._json(f"{_HF_API_URL}/models?{params}", self.request_timeout)
        results = []
        for item in payload[:self.max_results] if isinstance(payload, list) else []:
            tags = item.get("tags", [])
            results.append({"repo_id": self._clean(item.get("modelId") or item.get("id", ""), 193),
                            "revision": self._clean(item.get("sha", ""), 64),
                            "pipeline_tag": self._clean(item.get("pipeline_tag", ""), 80),
                            "license": next((tag.split(":", 1)[1] for tag in tags if tag.startswith("license:")), ""),
                            "downloads": item.get("downloads"), "gated": bool(item.get("gated"))})
        return {"query": self._clean(request["query"], 200), "results": results}

    def _download(self, request: dict[str, Any]) -> dict[str, Any]:
        repo, alias, revision = request["repo_id"].strip(), request["alias"], request.get("revision", "main")
        if not _REPO_RE.fullmatch(repo) or not alias or any(char not in _ALIAS_CHARS for char in alias):
            raise ResourceToolError("Invalid model repository or alias.")
        prior = [event for event in self._events() if event.get("kind") == "model_download"]
        if len(prior) >= self.max_downloads:
            raise ResourceToolError("Model download limit reached.")
        downloaded_before = sum(int(event.get("downloaded_bytes", 0) or 0) for event in prior)
        if downloaded_before >= self.max_bytes:
            raise ResourceToolError("Run model-download byte limit reached.")
        info_url = f"{_HF_API_URL}/models/{quote(repo, safe='/')}?{urlencode({'revision': revision, 'blobs': 'true'})}"
        info = self._json(info_url, self.request_timeout)
        if info.get("private") or info.get("gated"):
            raise ResourceToolError("Only public, ungated repositories can be downloaded.")
        sha = info.get("sha", "")
        if not isinstance(sha, str) or not _SHA_RE.fullmatch(sha):
            raise ResourceToolError("Model repository did not provide a pinned commit revision.")
        files, has_weights, known_size = [], False, 0
        for sibling in info.get("siblings", []):
            name = sibling.get("rfilename", "")
            if not isinstance(name, str) or chr(92) in name or Path(name).suffix.lower() not in _ALLOWED_SUFFIXES:
                continue
            relative = PurePosixPath(name)
            if relative.is_absolute() or any(part in {"", ".", ".."} for part in relative.parts):
                continue
            size = sibling.get("size") or (sibling.get("lfs") or {}).get("size")
            if size is not None and (type(size) is not int or size < 0):
                raise ResourceToolError("Model metadata has an invalid file size.")
            if size is None and Path(name).suffix.lower() in _WEIGHT_SUFFIXES:
                raise ResourceToolError("Model weight size is unavailable.")
            known_size += size or 0
            has_weights = has_weights or Path(name).suffix.lower() in _WEIGHT_SUFFIXES
            files.append({"name": name, "size": size})
        if not has_weights or not files:
            raise ResourceToolError("Repository has no supported weights and configuration files.")
        if known_size > self.max_bytes - downloaded_before:
            raise ResourceToolError("Model files exceed the remaining run download limit.")
        target_root = self.run_root / "resources" / "models" / alias
        if target_root.exists():
            raise ResourceToolError("Model alias already exists in this run.")
        target_root.mkdir(parents=True)
        deadline = time.monotonic() + self.download_timeout
        for item in files:
            relative = PurePosixPath(item["name"])
            target = target_root.joinpath(*relative.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(target.name + ".part")
            filename = "/".join(quote(part, safe="") for part in relative.parts)
            url = f"{_HF_FILES_URL}/{quote(repo, safe='/')}/resolve/{sha}/{filename}"
            with urlopen(Request(url, headers={"User-Agent": "GeneralAlgorithmSuperAgent/1.0"}),
                         timeout=self.request_timeout) as response:
                file_size = 0
                with partial.open("wb") as stream:
                    while True:
                        if time.monotonic() > deadline:
                            raise ResourceToolError("Model download exceeded its time limit.")
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        file_size += len(chunk)
                        self.downloaded_this_request += len(chunk)
                        if downloaded_before + self.downloaded_this_request > self.max_bytes:
                            raise ResourceToolError("Model download exceeded the run byte limit.")
                        if item["size"] is not None and file_size > item["size"]:
                            raise ResourceToolError("Model file exceeded its advertised size.")
                        stream.write(chunk)
                if item["size"] is not None and file_size != item["size"]:
                    raise ResourceToolError("Model file size differs from repository metadata.")
            partial.rename(target)
        return {"repo_id": repo, "requested_revision": revision, "resolved_revision": sha,
                "alias": alias, "resource_path": target_root.relative_to(self.run_root).as_posix(),
                "downloaded_bytes": self.downloaded_this_request, "files": [file["name"] for file in files[:40]]}

    @staticmethod
    def _clean(value: Any, limit: int) -> str:
        return re.sub(r"\s+", " ", str(value or "")).strip()[:limit]

    @staticmethod
    def _json(url: str, timeout: int) -> Any:
        request = Request(url, headers={"User-Agent": "GeneralAlgorithmSuperAgent/1.0"})
        with urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def _events(self) -> list[dict[str, Any]]:
        if not self.log_path.is_file():
            return []
        return [json.loads(line) for line in self.log_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def _append(self, event: dict[str, Any]) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(event, ensure_ascii=False) + "\n")
