from __future__ import annotations

import json
import logging
import time
import uuid
from collections import Counter

from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware


class Metrics:
    """Small in-process Prometheus-style metrics registry.

    Counters reset on restart and are per-process; scrape /api/metrics or
    replace with a shared exporter for multi-replica deployments.
    """

    def __init__(self) -> None:
        self.requests: Counter[tuple[str, str, int]] = Counter()
        self.ask_latency_seconds_total = 0.0
        self.ask_requests = 0
        self.documents_ingested = 0
        self.documents_replaced = 0
        self.duplicate_documents = 0

    def observe_request(self, method: str, path: str, status: int, duration: float) -> None:
        # Normalise the one path parameter to keep label cardinality bounded.
        route = "/api/documents/{id}" if path.startswith("/api/documents/") else path
        self.requests[(method, route, status)] += 1
        if route == "/api/ask" and method == "POST":
            self.ask_requests += 1
            self.ask_latency_seconds_total += duration

    def render(self) -> str:
        lines = [
            "# HELP fieldnotes_http_requests_total HTTP requests by method, route and status.",
            "# TYPE fieldnotes_http_requests_total counter",
        ]
        for (method, route, status), value in sorted(self.requests.items()):
            lines.append(
                f'fieldnotes_http_requests_total{{method="{method}",route="{route}",'
                f'status="{status}"}} {value}'
            )
        lines.extend(
            [
                "# HELP fieldnotes_ask_latency_seconds_total Total /api/ask handler time.",
                "# TYPE fieldnotes_ask_latency_seconds_total counter",
                f"fieldnotes_ask_latency_seconds_total {self.ask_latency_seconds_total:.6f}",
                "# HELP fieldnotes_ask_requests_total Total /api/ask requests.",
                "# TYPE fieldnotes_ask_requests_total counter",
                f"fieldnotes_ask_requests_total {self.ask_requests}",
                "# HELP fieldnotes_documents_ingested_total Documents indexed by this process.",
                "# TYPE fieldnotes_documents_ingested_total counter",
                f"fieldnotes_documents_ingested_total {self.documents_ingested}",
                "# HELP fieldnotes_documents_replaced_total Documents re-indexed in place.",
                "# TYPE fieldnotes_documents_replaced_total counter",
                f"fieldnotes_documents_replaced_total {self.documents_replaced}",
                "# HELP fieldnotes_duplicate_documents_total Duplicate uploads detected.",
                "# TYPE fieldnotes_duplicate_documents_total counter",
                f"fieldnotes_duplicate_documents_total {self.duplicate_documents}",
                "",
            ]
        )
        return "\n".join(lines)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for field in ("request_id", "method", "path", "status", "duration_ms"):
            value = getattr(record, field, None)
            if value is not None:
                payload[field] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(level: str, *, json_logs: bool) -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(
        JsonFormatter()
        if json_logs
        else logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    )
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level.upper())
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


class RequestContextMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, metrics: Metrics):
        super().__init__(app)
        self.metrics = metrics
        self.logger = logging.getLogger("fieldnotes.http")

    async def dispatch(self, request: Request, call_next):
        request_id = request.headers.get("x-request-id") or str(uuid.uuid4())
        request.state.request_id = request_id
        started = time.perf_counter()
        response = await call_next(request)
        duration = time.perf_counter() - started
        response.headers["x-request-id"] = request_id
        response.headers["x-response-time-ms"] = f"{duration * 1000:.2f}"
        self.metrics.observe_request(
            request.method, request.url.path, response.status_code, duration
        )
        self.logger.info(
            "http_request",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "duration_ms": round(duration * 1000, 2),
            },
        )
        return response
