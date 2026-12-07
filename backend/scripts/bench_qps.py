"""
Concurrency & Throughput Load Testing Script (QPS & P50/P95/P99)
Tests Docudex's L1/L2 Semantic Cache and async pipeline under 1, 10, and 50 concurrent requests.
Usage:
    python scripts/bench_qps.py
"""
import asyncio
import time
import urllib.parse
import urllib.request


BASE_URL = "http://localhost:8000/api/v1/search"
QUERIES = [
    "hybrid retrieval BM25 FAISS",
    "model inference latency optimization",
    "Corrective RAG evidence verification",
    "Knowledge Graph multi-hop reasoning",
]


def _single_request(query: str) -> float:
    url = f"{BASE_URL}?q={urllib.parse.quote(query)}&k=5"
    t0 = time.perf_counter()
    with urllib.request.urlopen(url, timeout=10.0) as resp:
        resp.read()
    return (time.perf_counter() - t0) * 1000.0


async def run_stage(concurrency: int, total_requests: int) -> None:
    sem = asyncio.Semaphore(concurrency)

    async def _worker(idx: int) -> float:
        async with sem:
            q = QUERIES[idx % len(QUERIES)]
            return await asyncio.to_thread(_single_request, q)

    t_start = time.perf_counter()
    latencies = await asyncio.gather(*[_worker(i) for i in range(total_requests)])
    wall_sec = max(0.001, time.perf_counter() - t_start)

    sorted_lat = sorted(latencies)
    p50 = sorted_lat[int(0.50 * (len(sorted_lat) - 1))]
    p95 = sorted_lat[int(0.95 * (len(sorted_lat) - 1))]
    p99 = sorted_lat[int(0.99 * (len(sorted_lat) - 1))]
    qps = total_requests / wall_sec

    print(
        f"Concurrency={concurrency:2d} | Requests={total_requests:3d} | "
        f"QPS={qps:6.1f} req/s | P50={p50:5.1f}ms | P95={p95:5.1f}ms | P99={p99:5.1f}ms"
    )


async def main() -> None:
    print(f"Benchmarking {BASE_URL} ...")
    for conc, total in [(1, 20), (10, 50), (50, 100)]:
        await run_stage(conc, total)


if __name__ == "__main__":
    asyncio.run(main())
