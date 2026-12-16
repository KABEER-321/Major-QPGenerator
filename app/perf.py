# app/perf.py
# Thread-safe performance and API-call telemetry for QPGen generation jobs.

from __future__ import annotations

import contextlib
import contextvars
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Iterator, Optional

_CURRENT_METRICS: contextvars.ContextVar[Optional["GenerationMetrics"]] = contextvars.ContextVar(
    "qpgen_current_metrics", default=None
)


@dataclass
class GenerationMetrics:
    """Thread-safe timing and counter container for a single generation or export job."""

    job_name: str = "generation"
    start_time: float = field(default_factory=time.perf_counter)
    total_duration_s: float = 0.0
    retrieval_duration_s: float = 0.0
    validation_duration_s: float = 0.0
    assembly_duration_s: float = 0.0
    pdf_duration_s: float = 0.0
    call_durations_s: list[float] = field(default_factory=list)
    retry_calls: int = 0
    rate_limit_errors: int = 0
    retry_delay_s: float = 0.0
    candidates_generated: int = 0
    candidates_accepted: int = 0
    candidates_rejected: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    @property
    def gemini_calls(self) -> int:
        with self._lock:
            return len(self.call_durations_s)

    def record_gemini_call(self, duration_s: float, *, is_retry: bool = False) -> None:
        with self._lock:
            self.call_durations_s.append(round(duration_s, 3))
            if is_retry:
                self.retry_calls += 1

    def record_rate_limit(self, delay_s: float = 0.0) -> None:
        with self._lock:
            self.rate_limit_errors += 1
            self.retry_delay_s += delay_s

    def add_retrieval_time(self, duration_s: float) -> None:
        with self._lock:
            self.retrieval_duration_s += duration_s

    def add_validation_time(self, duration_s: float) -> None:
        with self._lock:
            self.validation_duration_s += duration_s

    def add_assembly_time(self, duration_s: float) -> None:
        with self._lock:
            self.assembly_duration_s += duration_s

    def add_pdf_time(self, duration_s: float) -> None:
        with self._lock:
            self.pdf_duration_s += duration_s

    def record_candidates(self, *, generated: int = 0, accepted: int = 0, rejected: int = 0) -> None:
        with self._lock:
            self.candidates_generated += generated
            self.candidates_accepted += accepted
            self.candidates_rejected += rejected

    def finish(self) -> float:
        with self._lock:
            self.total_duration_s = time.perf_counter() - self.start_time
            return self.total_duration_s

    def to_dict(self) -> dict:
        with self._lock:
            total = self.total_duration_s or (time.perf_counter() - self.start_time)
            return {
                "job_name": self.job_name,
                "total_duration_s": round(total, 3),
                "gemini_calls": len(self.call_durations_s),
                "call_durations_s": list(self.call_durations_s),
                "retry_calls": self.retry_calls,
                "rate_limit_errors": self.rate_limit_errors,
                "retry_delay_s": round(self.retry_delay_s, 3),
                "retrieval_duration_s": round(self.retrieval_duration_s, 3),
                "validation_duration_s": round(self.validation_duration_s, 3),
                "assembly_duration_s": round(self.assembly_duration_s, 3),
                "pdf_duration_s": round(self.pdf_duration_s, 3),
                "candidates_generated": self.candidates_generated,
                "candidates_accepted": self.candidates_accepted,
                "candidates_rejected": self.candidates_rejected,
            }

    def log_summary(self, log: logging.Logger) -> None:
        d = self.to_dict()
        log.info(
            "PERF [%s] total=%.2fs | gemini_calls=%d (retries=%d, 429/503=%d, backoff=%.2fs, per_call=%s) | "
            "retrieval=%.2fs | validation=%.2fs | assembly=%.2fs | pdf=%.2fs | "
            "candidates(gen=%d, acc=%d, rej=%d)",
            d["job_name"],
            d["total_duration_s"],
            d["gemini_calls"],
            d["retry_calls"],
            d["rate_limit_errors"],
            d["retry_delay_s"],
            d["call_durations_s"],
            d["retrieval_duration_s"],
            d["validation_duration_s"],
            d["assembly_duration_s"],
            d["pdf_duration_s"],
            d["candidates_generated"],
            d["candidates_accepted"],
            d["candidates_rejected"],
        )


def get_current_metrics() -> Optional[GenerationMetrics]:
    """Return the active GenerationMetrics for the current context, if any."""
    return _CURRENT_METRICS.get()


@contextlib.contextmanager
def track_generation_metrics(job_name: str, log: Optional[logging.Logger] = None) -> Iterator[GenerationMetrics]:
    """Context manager that binds a GenerationMetrics instance and logs its summary on exit."""
    metrics = GenerationMetrics(job_name=job_name)
    token = _CURRENT_METRICS.set(metrics)
    try:
        yield metrics
    finally:
        metrics.finish()
        if log is not None:
            metrics.log_summary(log)
        _CURRENT_METRICS.reset(token)
