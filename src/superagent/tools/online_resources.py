"""Bounded, run-local research search and public pretrained-model access."""
import json
import re
import time
import uuid
from datetime import datetime, timezone
from html import unescape
from http.client import IncompleteRead
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import Request, urlopen

_CROSSREF_URL = "https://api.crossref.org/works"
_HF_API_URL = "https://huggingface.co/api"
_HF_FILES_URL = "https://huggingface.co"
_WEIGHT_SUFFIXES = {".safetensors", ".bin", ".onnx", ".tflite"}
_ALLOWED_SUFFIXES = _WEIGHT_SUFFIXES | {".json", ".txt", ".model", ".vocab", ".merges", ".tiktoken"}
_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
_SHA_RE = re.compile(r"^[0-9a-fA-F]{40,64}$")
_ALIAS_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-")
MAX_NETWORK_ATTEMPTS = 2
RESOURCE_RETRY_DELAY_SECONDS = 0.25
_RETRYABLE_HTTP_STATUSES = {408, 425, 429, 500, 502, 503, 504}
_NETWORK_ERRORS = (HTTPError, URLError, TimeoutError, ConnectionError, IncompleteRead)


class ResourceToolError(Exception):
    """An expected request or resource-limit failure."""

    failure_type = "resource_error"
    retryable = False
    http_status: int | None = None


class ResourceRequestError(ResourceToolError):
    def __init__(self, message: str, failure_type: str, retryable: bool,
                 http_status: int | None = None) -> None:
        super().__init__(message)
        self.failure_type = failure_type
        self.retryable = retryable
        self.http_status = http_status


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
            kind, status = event.get("kind"), event.get("status")
            if kind not in {"paper_search", "model_search", "model_download", "reference_read"}:
                continue
            request = event.get("request", {})
            entry = {key: event.get(key) for key in (
                "event_id", "kind", "status", "network_attempts", "network_retries", "downloaded_bytes",
            )}
            if kind in {"paper_search", "model_search"}:
                entry["query"] = event.get("query") or request.get("query")
                if status == "success":
                    entry["results"] = event.get("results", [])
            elif kind == "reference_read":
                entry["url"] = request.get("url")
                if status == "success":
                    entry.update(text=event.get("text"), truncated=event.get("truncated"))
            else:
                entry.update({key: event.get(key, request.get(key)) for key in (
                    "repo_id", "alias", "resolved_revision", "files",
                )})
                entry["requested_revision"] = event.get("requested_revision", request.get("revision", "main"))
            if status != "success":
                entry.update({key: event.get(key) for key in (
                    "error_summary", "failure_type", "retryable", "http_status",
                )})
            history.append(entry)
            if status == "success" and kind == "model_download":
                alias, relpath = event.get("alias"), event.get("resource_path")
                if alias and relpath and (self.run_root / relpath).is_dir():
                    available[alias] = {"path": relpath, "repo_id": event.get("repo_id"),
                                        "revision": event.get("resolved_revision"), "files": event.get("files", [])}
        return history[-8:], available

    def execute_requests(self, requests: list[dict[str, Any]], candidate_id: str) -> list[dict[str, Any]]:
        output = []
        for request in requests[:self.max_requests]:
            self.downloaded_this_request = 0
            self.network_attempts = 0
            self.network_retries = 0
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
                elif request["kind"] == "reference_read":
                    event.update(self._reference_read(request))
                else:
                    event.update(self._download(request, event["event_id"]))
                event["status"] = "success"
            except Exception as exc:
                event["status"] = "failed"
                event["error_summary"] = str(exc) if isinstance(exc, ResourceToolError) else f"Request failed ({type(exc).__name__})."
                event["failure_type"] = getattr(exc, "failure_type", "internal_error")
                event["retryable"] = bool(getattr(exc, "retryable", False))
                event["http_status"] = getattr(exc, "http_status", None)
            event["network_attempts"] = self.network_attempts
            event["network_retries"] = self.network_retries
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

    def _reference_read(self, request: dict[str, Any]) -> dict[str, Any]:
        url = request["url"]
        parsed = urlsplit(url)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
            raise ResourceToolError("Reference URL must be public HTTPS without embedded credentials.")
        deadline = time.monotonic() + self.request_timeout
        for attempt in range(MAX_NETWORK_ATTEMPTS):
            try:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Reference read exceeded its time limit.")
                self.network_attempts += 1
                with urlopen(Request(url, headers={"User-Agent": "GeneralAlgorithmSuperAgent/1.0"}), timeout=remaining) as response:
                    content_type = response.headers.get("Content-Type", "")
                    if "pdf" in content_type or "octet-stream" in content_type:
                        raise ResourceToolError("Read a paper's HTML/abstract or a raw text implementation URL.")
                    body = bytearray()
                    while len(body) < 262145:
                        self._set_response_timeout(response, deadline - time.monotonic())
                        chunk = response.read1(min(65536, 262145 - len(body)))
                        if not chunk:
                            break
                        body.extend(chunk)
                    self.downloaded_this_request += len(body)
                text = body[:262144].decode("utf-8", errors="replace")
                if "html" in content_type:
                    text = re.sub(r"<(script|style)\b[^>]*>.*?</\1>", "", text, flags=re.S | re.I)
                    text = unescape(re.sub(r"<[^>]+>", " ", text))
                    text = re.sub(r"[ \t]+", " ", text)
                limit = min(12000, max(1, int(request["max_chars"])))
                return {"url": url, "text": text[:limit], "truncated": len(body) > 262144 or len(text) > limit}
            except _NETWORK_ERRORS as exc:
                failure = self._network_error(exc)
                if not failure.retryable or attempt + 1 >= MAX_NETWORK_ATTEMPTS or not self._pause_before_retry(deadline):
                    raise failure from None

    def _download(self, request: dict[str, Any], event_id: str) -> dict[str, Any]:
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
        siblings = info.get("siblings", [])
        supported = [item for item in siblings if isinstance(item.get("rfilename"), str) and (
            Path(item["rfilename"]).suffix.lower() != ".bin"
            or re.fullmatch(r"pytorch_model(?:-\d+-of-\d+)?\.bin", PurePosixPath(item["rfilename"]).name))]
        weight_format = next((suffix for suffix in (".safetensors", ".bin", ".onnx", ".tflite")
                              if any(Path(item["rfilename"]).suffix.lower() == suffix for item in supported)), None)
        files, has_weights, known_size = [], False, 0
        for sibling in supported:
            name = sibling.get("rfilename", "")
            if not isinstance(name, str) or chr(92) in name or Path(name).suffix.lower() not in _ALLOWED_SUFFIXES:
                continue
            if Path(name).suffix.lower() in _WEIGHT_SUFFIXES and Path(name).suffix.lower() != weight_format:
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
        models_root = self.run_root / "resources" / "models"
        target_root = models_root / alias
        if target_root.exists():
            raise ResourceToolError("Model alias already exists in this run.")
        staging_root = models_root / ".staging" / event_id
        staging_root.mkdir(parents=True)
        deadline = time.monotonic() + self.download_timeout
        for item in files:
            relative = PurePosixPath(item["name"])
            target = staging_root.joinpath(*relative.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(target.name + ".part")
            filename = "/".join(quote(part, safe="") for part in relative.parts)
            url = f"{_HF_FILES_URL}/{quote(repo, safe='/')}/resolve/{sha}/{filename}"
            self._download_file(url, partial, item["size"], deadline, downloaded_before)
            partial.rename(target)
        if target_root.exists():
            raise ResourceToolError("Model alias already exists in this run.")
        staging_root.rename(target_root)
        return {"repo_id": repo, "requested_revision": revision, "resolved_revision": sha,
                "alias": alias, "resource_path": target_root.relative_to(self.run_root).as_posix(),
                "downloaded_bytes": self.downloaded_this_request, "files": [file["name"] for file in files[:40]]}

    def _download_file(self, url: str, partial: Path, expected_size: int | None,
                       deadline: float, downloaded_before: int) -> None:
        for attempt in range(MAX_NETWORK_ATTEMPTS):
            try:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ResourceToolError("Model download exceeded its time limit.")
                request = Request(url, headers={"User-Agent": "GeneralAlgorithmSuperAgent/1.0"})
                self.network_attempts += 1
                with urlopen(request, timeout=min(self.request_timeout, remaining)) as response:
                    file_size = 0
                    with partial.open("wb") as stream:
                        while True:
                            if time.monotonic() > deadline:
                                raise ResourceToolError("Model download exceeded its time limit.")
                            self._set_response_timeout(
                                response, min(self.request_timeout, deadline - time.monotonic())
                            )
                            remaining_bytes = self.max_bytes - downloaded_before - self.downloaded_this_request
                            chunk = response.read1(min(1024 * 1024, max(1, remaining_bytes + 1)))
                            if not chunk:
                                remaining_response_bytes = getattr(response, "length", None)
                                if remaining_response_bytes is not None and remaining_response_bytes > 0:
                                    raise ResourceRequestError(
                                        "Model file response ended before its advertised size.",
                                        "incomplete_download", True,
                                    )
                                break
                            file_size += len(chunk)
                            self.downloaded_this_request += len(chunk)
                            if downloaded_before + self.downloaded_this_request > self.max_bytes:
                                raise ResourceToolError("Model download exceeded the run byte limit.")
                            if expected_size is not None and file_size > expected_size:
                                raise ResourceToolError("Model file exceeded its advertised size.")
                            stream.write(chunk)
                if expected_size is not None and file_size != expected_size:
                    raise ResourceRequestError("Model file size differs from repository metadata.",
                                               "incomplete_download", True)
                return
            except ResourceRequestError as exc:
                if not exc.retryable or attempt + 1 >= MAX_NETWORK_ATTEMPTS:
                    raise
                if not self._pause_before_retry(deadline):
                    raise ResourceToolError("Model download exceeded its time limit.") from None
            except _NETWORK_ERRORS as exc:
                if isinstance(exc, IncompleteRead):
                    self.downloaded_this_request += len(exc.partial)
                    if downloaded_before + self.downloaded_this_request > self.max_bytes:
                        raise ResourceToolError("Model download exceeded the run byte limit.") from None
                failure = self._network_error(exc)
                if not failure.retryable or attempt + 1 >= MAX_NETWORK_ATTEMPTS:
                    raise failure from None
                if not self._pause_before_retry(deadline):
                    raise ResourceToolError("Model download exceeded its time limit.") from None

    def _pause_before_retry(self, deadline: float | None = None) -> bool:
        delay = RESOURCE_RETRY_DELAY_SECONDS
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= delay:
                return False
        self.network_retries += 1
        time.sleep(delay)
        return True

    @staticmethod
    def _network_error(exc: Exception) -> ResourceRequestError:
        status = exc.code if isinstance(exc, HTTPError) else None
        retryable = status in _RETRYABLE_HTTP_STATUSES if status is not None else True
        if isinstance(exc, HTTPError):
            exc.close()
        reason = f"HTTP {status}" if status is not None else type(exc).__name__
        return ResourceRequestError(f"Network request failed ({reason}).",
                                    "transient_network" if retryable else "http_error",
                                    retryable, status)

    @staticmethod
    def _set_response_timeout(response: Any, seconds: float) -> None:
        if seconds <= 0:
            raise TimeoutError("Network response exceeded its total time limit.")
        body = getattr(response, "fp", response)
        raw_stream = getattr(body, "raw", None)
        if raw_stream is None:
            raw_stream = getattr(getattr(body, "fp", None), "raw", None)
        sock = getattr(raw_stream, "_sock", None)
        if sock is not None:
            sock.settimeout(seconds)

    @staticmethod
    def _clean(value: Any, limit: int) -> str:
        return re.sub(r"\s+", " ", str(value or "")).strip()[:limit]

    def _json(self, url: str, timeout: int) -> Any:
        request = Request(url, headers={"User-Agent": "GeneralAlgorithmSuperAgent/1.0"})
        deadline = time.monotonic() + timeout
        for attempt in range(MAX_NETWORK_ATTEMPTS):
            try:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Network request exceeded its total time limit.")
                attempt_deadline = min(deadline, time.monotonic() + timeout)
                self.network_attempts += 1
                with urlopen(request, timeout=min(timeout, remaining)) as response:
                    chunks = []
                    while True:
                        self._set_response_timeout(
                            response, min(timeout, attempt_deadline - time.monotonic())
                        )
                        chunk = response.read1(65536)
                        if not chunk:
                            remaining_response_bytes = getattr(response, "length", None)
                            if remaining_response_bytes is not None and remaining_response_bytes > 0:
                                raise ResourceRequestError(
                                    "Resource response ended before its advertised size.",
                                    "incomplete_response", True,
                                )
                            break
                        chunks.append(chunk)
                    try:
                        return json.loads(b"".join(chunks).decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                        raise ResourceRequestError(
                            "Resource service returned an incomplete or invalid JSON response.",
                            "invalid_response", True,
                        ) from exc
            except ResourceRequestError as failure:
                if not failure.retryable or attempt + 1 >= MAX_NETWORK_ATTEMPTS:
                    raise
                if not self._pause_before_retry(deadline):
                    raise failure from None
            except _NETWORK_ERRORS as exc:
                failure = self._network_error(exc)
                if not failure.retryable or attempt + 1 >= MAX_NETWORK_ATTEMPTS:
                    raise failure from None
                if not self._pause_before_retry(deadline):
                    raise failure from None

    def _events(self) -> list[dict[str, Any]]:
        if not self.log_path.is_file():
            return []
        return [json.loads(line) for line in self.log_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def _append(self, event: dict[str, Any]) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(event, ensure_ascii=False) + "\n")
