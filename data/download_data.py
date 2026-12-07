"""Download and prepare the Financial PhraseBank v1.0 dataset.

Source:
    Malo et al. (2014), "Good Debt or Bad Debt: Detecting Semantic Orientations
    in Economic Texts", Journal of the Association for Information Science and
    Technology (JASIST), hosted on Hugging Face Hub (`takala/financial_phrasebank`).

Usage:
    uv run python data/download_data.py
"""

from __future__ import annotations

import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

DATASET_URL = (
    "https://huggingface.co/datasets/takala/financial_phrasebank/"
    "resolve/main/data/FinancialPhraseBank-v1.0.zip"
)

AGREEMENT_FILES = {
    "all_agree": "FinancialPhraseBank-v1.0/Sentences_AllAgree.txt",
    "75_agree": "FinancialPhraseBank-v1.0/Sentences_75Agree.txt",
    "66_agree": "FinancialPhraseBank-v1.0/Sentences_66Agree.txt",
    "50_agree": "FinancialPhraseBank-v1.0/Sentences_50Agree.txt",
}

VALID_LABELS = {"negative", "neutral", "positive"}
LABEL_TO_ID = {"negative": 0, "neutral": 1, "positive": 2}

DATA_DIR = Path(__file__).resolve().parent
RAW_DIR = DATA_DIR / "raw"
ZIP_PATH = RAW_DIR / "FinancialPhraseBank-v1.0.zip"


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def download_archive(url: str = DATASET_URL, dest: Path = ZIP_PATH) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"[cache] Archive already exists at {dest}")
        return dest

    print(f"[download] Fetching {url} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "ml-zoomcamp-capstone1/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        payload = resp.read()

    dest.write_bytes(payload)
    print(f"[download] Saved {len(payload):,} bytes (sha256={sha256_bytes(payload)[:16]}...)")
    return dest


def parse_sentence_file(raw_bytes: bytes) -> pd.DataFrame:
    """Parse latin-1 encoded `sentence@label` lines using rsplit on `@`."""
    rows: list[dict[str, str]] = []
    text = raw_bytes.decode("latin-1")
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        if "@" not in line:
            raise ValueError(f"Missing '@' delimiter on line {line_no}: {line[:80]!r}")
        sentence, label = line.rsplit("@", 1)
        sentence = " ".join(sentence.strip().split())
        label = label.strip().lower()
        if label not in VALID_LABELS:
            raise ValueError(f"Unexpected label {label!r} on line {line_no}")
        rows.append({"sentence": sentence, "label": label})
    return pd.DataFrame(rows)


def build_datasets(zip_path: Path = ZIP_PATH) -> dict:
    summary: dict[str, dict] = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        for subset_name, member_path in AGREEMENT_FILES.items():
            raw_bytes = zf.read(member_path)
            df_raw = parse_sentence_file(raw_bytes)
            n_raw = len(df_raw)

            # Inspect exact text duplicates (and label conflicts if any)
            n_dup_sentences = int(df_raw.duplicated(subset=["sentence"]).sum())
            label_conflicts = int(
                (df_raw.groupby("sentence")["label"].nunique() > 1).sum()
            )

            # Keep first occurrence of deduplicated sentence to prevent train/val/test leakage
            df_clean = (
                df_raw.drop_duplicates(subset=["sentence"], keep="first")
                .reset_index(drop=True)
            )
            df_clean["label_id"] = df_clean["label"].map(LABEL_TO_ID)

            summary[subset_name] = {
                "raw_rows": n_raw,
                "duplicate_sentences": n_dup_sentences,
                "label_conflicts": label_conflicts,
                "clean_rows": len(df_clean),
                "class_counts": df_clean["label"].value_counts().to_dict(),
            }

            if subset_name == "50_agree":
                out_csv = DATA_DIR / "financial_phrasebank_50agree.csv"
                df_clean.to_csv(out_csv, index=False, encoding="utf-8")
                print(f"[write] Primary dataset -> {out_csv} ({len(df_clean):,} rows)")
            elif subset_name == "all_agree":
                out_csv = DATA_DIR / "financial_phrasebank_allagree.csv"
                df_clean.to_csv(out_csv, index=False, encoding="utf-8")
                print(f"[write] High-agreement subset -> {out_csv} ({len(df_clean):,} rows)")

    meta = {
        "source_url": DATASET_URL,
        "archive_sha256": sha256_bytes(zip_path.read_bytes()),
        "subsets": summary,
    }
    meta_path = DATA_DIR / "dataset_summary.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[write] Metadata summary -> {meta_path}")
    return meta


def main() -> None:
    zip_path = download_archive()
    meta = build_datasets(zip_path)
    print("\n=== Dataset Summary ===")
    for name, info in meta["subsets"].items():
        print(
            f"  {name:10s}: raw={info['raw_rows']:4d}, "
            f"dups={info['duplicate_sentences']:2d}, "
            f"conflicts={info['label_conflicts']}, "
            f"clean={info['clean_rows']:4d}, "
            f"classes={info['class_counts']}"
        )


if __name__ == "__main__":
    main()

