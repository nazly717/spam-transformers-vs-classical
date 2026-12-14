"""CPU inference latency per message (MVP-6, issue #10)."""
from __future__ import annotations

import statistics
import time


def median_latency_ms(predict_one, texts, repeats: int = 3, warmup: int = 5) -> float:
    """Median time to classify ONE message, in milliseconds, on the current CPU."""
    texts = list(texts)
    for t in texts[:warmup]:
        predict_one(t)
    times = []
    for _ in range(repeats):
        for t in texts:
            start = time.perf_counter()
            predict_one(t)
            times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times)
