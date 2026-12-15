"""Structured JSON logging with a per-request id (contextvar)."""
from __future__ import annotations

import contextvars
import json
import logging
import sys
import time

request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")
_STD = set(logging.LogRecord("", 0, "", 0, "", (), None).__dict__) | {"message", "asctime"}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        msg = record.getMessage()
        out: dict = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)) + f".{int(record.msecs):03d}Z",
                     "level": record.levelname, "logger": record.name, "request_id": request_id_var.get()}
        try:  # modules that already log JSON (observability, token ledger) are merged, not double-encoded
            parsed = json.loads(msg) if msg.startswith("{") else None
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            out.update(parsed)
        else:
            out["msg"] = msg
        out.update({k: v for k, v in record.__dict__.items() if k not in _STD and not k.startswith("_")})
        if record.exc_info:
            out["exc"] = self.formatException(record.exc_info)
        return json.dumps(out, default=str)


def configure_logging(level: str = "INFO") -> None:
    root = logging.getLogger()
    if not any(getattr(h, "_hrag", False) for h in root.handlers):
        h = logging.StreamHandler(sys.stdout)
        h._hrag = True  # type: ignore[attr-defined]
        h.setFormatter(JsonFormatter())
        root.handlers = [h]
    root.setLevel(level.upper())
    logging.getLogger("uvicorn.access").disabled = True   # replaced by our own access log line
