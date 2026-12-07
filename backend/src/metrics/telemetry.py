"""
Real-Time Pipeline Telemetry (p50/p95/p99, Cache Hit Rates) & 3-State Circuit Breaker
(inspired by research_paper_search_engine, seekr, and verix-search).
"""
from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any, Deque, Dict, List


class CircuitBreaker:
    """3-state circuit breaker: closed -> open -> half_open."""

    def __init__(self, failure_threshold: int = 3, cooldown_seconds: float = 60.0) -> None:
        self.failure_threshold = failure_threshold
        self.cooldown_seconds = cooldown_seconds
        self._lock = threading.Lock()
        self.failures = 0
        self.state = "closed"
        self.opened_at = 0.0

    def is_open(self) -> bool:
        with self._lock:
            if self.state == "open":
                if (time.time() - self.opened_at) >= self.cooldown_seconds:
                    self.state = "half_open"
                    return False
                return True
            return False

    def record_success(self) -> None:
        with self._lock:
            self.failures = 0
            self.state = "closed"

    def record_failure(self) -> None:
        with self._lock:
            self.failures += 1
            if self.failures >= self.failure_threshold:
                self.state = "open"
                self.opened_at = time.time()

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "state": self.state,
                "failures": self.failures,
                "cooldown_seconds": self.cooldown_seconds,
            }


class PipelineTelemetry:
    """Thread-safe rolling latency (p50/p95/p99) and cache telemetry collector."""

    def __init__(self, window_size: int = 500) -> None:
        self._lock = threading.Lock()
        self._latencies: Deque[float] = deque(maxlen=window_size)
        self.total_queries = 0
        self.l1_hits = 0
        self.l2_hits = 0
        self.cache_misses = 0
        self.errors = 0

    def record_query(self, latency_ms: float, cache_tier: str = "miss", error: bool = False) -> None:
        with self._lock:
            self.total_queries += 1
            self._latencies.append(float(latency_ms))
            if cache_tier == "L1-exact":
                self.l1_hits += 1
            elif cache_tier == "L2-semantic":
                self.l2_hits += 1
            else:
                self.cache_misses += 1
            if error:
                self.errors += 1

    @staticmethod
    def _percentile(sorted_vals: List[float], pct: float) -> float:
        if not sorted_vals:
            return 0.0
        idx = min(len(sorted_vals) - 1, max(0, int(round((pct / 100.0) * (len(sorted_vals) - 1)))))
        return round(sorted_vals[idx], 2)

    def get_summary(self) -> Dict[str, Any]:
        with self._lock:
            vals = sorted(self._latencies)
            hits = self.l1_hits + self.l2_hits
            return {
                "total_queries": self.total_queries,
                "cache": {
                    "l1_hits": self.l1_hits,
                    "l2_hits": self.l2_hits,
                    "misses": self.cache_misses,
                    "hit_rate": round(hits / max(1, self.total_queries), 3),
                },
                "latency_ms": {
                    "p50": self._percentile(vals, 50),
                    "p95": self._percentile(vals, 95),
                    "p99": self._percentile(vals, 99),
                    "mean": round(sum(vals) / max(1, len(vals)), 2),
                    "min": round(vals[0], 2) if vals else 0.0,
                    "max": round(vals[-1], 2) if vals else 0.0,
                },
                "error_rate": round(self.errors / max(1, self.total_queries), 4),
            }
