"""Performance of the running API (latency and throughput) and of CPU inference (local mode).

Usage: python scripts/benchmark_api.py --url http://127.0.0.1:5000 --key YOUR_API_KEY
Writes docs/results/api_benchmark.json and docs/figures/api_latency.png.
"""

import argparse
import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
SAMPLES = sorted((ROOT / "app" / "samples").glob("*.jpg"))
QUESTIONS = ["how do I kill a job?", "my job ran out of memory", "how do I connect to the cluster?",
             "which modules are installed", "is my job still pending?"]


def summary(latencies, seconds=None):
    ordered = sorted(latencies)
    result = {"requests": len(ordered), "average_ms": round(statistics.fmean(ordered), 1),
              "p50_ms": round(ordered[len(ordered) // 2], 1), "p95_ms": round(ordered[int(len(ordered) * 0.95) - 1], 1),
              "max_ms": round(ordered[-1], 1)}
    if seconds:
        result["throughput_rps"] = round(len(ordered) / seconds, 1)
    return result


def timed_post(url, headers, text=None, image=None):
    files = {"image": (image.name, image.read_bytes())} if image else None
    start = time.perf_counter()
    response = requests.post(f"{url}/api/chat", data={"text": text or ""}, files=files, headers=headers, timeout=60)
    response.raise_for_status()
    return (time.perf_counter() - start) * 1000


def benchmark_api(url, headers, text_requests=100, image_requests=50, users=8, concurrent_requests=200):
    timed_post(url, headers, "hello")  # warm-up
    text = [timed_post(url, headers, QUESTIONS[i % len(QUESTIONS)]) for i in range(text_requests)]
    image = [timed_post(url, headers, image=SAMPLES[i % len(SAMPLES)]) for i in range(image_requests)]
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=users) as pool:
        concurrent = list(pool.map(lambda i: timed_post(url, headers, QUESTIONS[i % len(QUESTIONS)]),
                                   range(concurrent_requests)))
    concurrent_seconds = time.perf_counter() - start
    return {"text (API, GPU)": text, "screenshot (API, GPU)": image,
            f"text, {users} simultaneous users (API)": concurrent}, concurrent_seconds


def benchmark_cpu(text_runs=100, image_runs=30):
    """Inference inside the process on CPU, as in the app's local mode (without HTTP)."""
    from src.assistant import HPCAssistant
    assistant = HPCAssistant(root=ROOT, device="cpu")
    assistant.classify_text("hello")
    assistant.classify_image(SAMPLES[0])
    text, image = [], []
    for i in range(text_runs):
        start = time.perf_counter()
        assistant.classify_text(QUESTIONS[i % len(QUESTIONS)])
        text.append((time.perf_counter() - start) * 1000)
    for i in range(image_runs):
        start = time.perf_counter()
        assistant.classify_image(SAMPLES[i % len(SAMPLES)])
        image.append((time.perf_counter() - start) * 1000)
    return {"text (local mode, CPU)": text, "screenshot (local mode, CPU)": image}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:5000")
    parser.add_argument("--key", default="")
    args = parser.parse_args()
    url, headers = args.url.rstrip("/"), ({"X-API-Key": args.key} if args.key else {})

    api, concurrent_seconds = benchmark_api(url, headers)
    cpu = benchmark_cpu()
    concurrent_label = next(label for label in api if "simultaneous" in label)
    results = {label: summary(values, concurrent_seconds if label == concurrent_label else None)
               for label, values in {**api, **cpu}.items()}
    server = requests.get(f"{url}/api/metrics", headers=headers, timeout=10).json()

    (ROOT / "docs" / "results").mkdir(parents=True, exist_ok=True)
    with open(ROOT / "docs" / "results" / "api_benchmark.json", "w", encoding="utf-8") as f:
        json.dump({"date": time.strftime("%Y-%m-%d %H:%M"), "results": results, "server_metrics": server}, f, indent=2)
    for label, result in results.items():
        print(f"{label:<40} {result}")

    fig, ax = plt.subplots(figsize=(11, 4.8))
    labels = list(results)
    ax.boxplot([({**api, **cpu})[label] for label in labels], vert=False, showfliers=False)
    ax.set_yticks(range(1, len(labels) + 1), labels)
    ax.set_xscale("log")
    ax.set_xlabel("Latency per request (ms, log scale)")
    ax.set_title("Response time of the assistant")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(ROOT / "docs" / "figures" / "api_latency.png", dpi=150, bbox_inches="tight")
    print("Saved docs/results/api_benchmark.json and docs/figures/api_latency.png")
