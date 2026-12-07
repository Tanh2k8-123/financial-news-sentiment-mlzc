"""Smoke test script for a running Financial News Sentiment API.

Usage:
    uv run python test.py
    uv run python test.py --url http://localhost:7860
    uv run python test.py --url https://<your-space>.hf.space
"""

from __future__ import annotations

import argparse
import json
import sys

import requests

SAMPLE_HEADLINES = [
    (
        "positive",
        "Operating profit rose to EUR 13.1 mn from EUR 8.7 mn in the corresponding period in 2007.",
    ),
    (
        "negative",
        "The company issued a profit warning and expects net sales to decline sharply amid weaker demand.",
    ),
    (
        "neutral",
        "The annual general meeting of shareholders will be held on April 15 in Helsinki.",
    ),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Test Financial News Sentiment API")
    parser.add_argument(
        "--url",
        default="http://localhost:7860",
        help="Base URL of the deployed service (default: http://localhost:7860)",
    )
    args = parser.parse_args()
    base = args.url.rstrip("/")

    print(f"1) Checking GET {base}/health ...")
    r = requests.get(f"{base}/health", timeout=15)
    r.raise_for_status()
    print("   Health:", json.dumps(r.json(), indent=2))

    print(f"\n2) Checking GET {base}/model-info ...")
    r = requests.get(f"{base}/model-info", timeout=15)
    r.raise_for_status()
    info = r.json()
    print(f"   Active backend: {info['active_backend']}")

    print(f"\n3) Checking POST {base}/predict ...")
    for expected, text in SAMPLE_HEADLINES:
        r = requests.post(f"{base}/predict", json={"text": text}, timeout=15)
        r.raise_for_status()
        res = r.json()
        print(
            f"   [expected={expected:8s} | got={res['sentiment']:8s} | "
            f"conf={res['confidence']:.3f} | risk_alert={res['risk_alert']!s:5s} | "
            f"{res['latency_ms']:.1f}ms]\n"
            f"     \"{text[:85]}\""
        )

    print(f"\n4) Checking POST {base}/predict/batch ...")
    r = requests.post(
        f"{base}/predict/batch",
        json={"texts": [text for _, text in SAMPLE_HEADLINES]},
        timeout=15,
    )
    r.raise_for_status()
    batch = r.json()
    print(f"   Batch count={batch['count']}, total_latency_ms={batch['total_latency_ms']}")
    print("\nAll API checks passed!")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"API smoke test failed: {exc}", file=sys.stderr)
        sys.exit(1)

