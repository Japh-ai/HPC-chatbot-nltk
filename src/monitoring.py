"""Basic in-memory monitoring: request counts, errors, latency and agent actions."""

import statistics
import threading
import time
from collections import Counter, deque


class Metrics:
    def __init__(self, window=1000):
        self.started = time.time()
        self._lock = threading.Lock()
        self.requests = Counter()               # endpoint -> requests
        self.status = Counter()                 # HTTP status -> responses
        self.actions = Counter()                # agent action -> times chosen
        self.latencies = deque(maxlen=window)   # latency of the last requests, in ms

    def record_request(self, endpoint, status, latency_ms):
        with self._lock:
            self.requests[endpoint] += 1
            self.status[status] += 1
            self.latencies.append(latency_ms)

    def record_action(self, action):
        with self._lock:
            self.actions[action] += 1

    def snapshot(self):
        with self._lock:
            latencies = sorted(self.latencies)
            total = sum(self.requests.values())
            errors = sum(count for status, count in self.status.items() if status >= 400)
            return {
                "uptime_seconds": round(time.time() - self.started),
                "total_requests": total,
                "error_rate": round(errors / total, 4) if total else 0.0,
                "requests_by_endpoint": dict(self.requests),
                "responses_by_status": {str(s): c for s, c in sorted(self.status.items())},
                "agent_actions": dict(self.actions),
                "latency_ms": {
                    "average": round(statistics.fmean(latencies), 1) if latencies else None,
                    "p50": round(latencies[len(latencies) // 2], 1) if latencies else None,
                    "p95": round(latencies[int(len(latencies) * 0.95) - 1], 1) if latencies else None,
                    "max": round(latencies[-1], 1) if latencies else None,
                },
            }
