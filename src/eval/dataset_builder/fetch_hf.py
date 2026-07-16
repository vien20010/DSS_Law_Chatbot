"""Bước 1 — Tải & cache dataset HuggingFace về data/raw/ (idempotent)."""

import os
import sys

sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../../")))

from src.eval.dataset_builder import config


def fetch_thangvip(force: bool = False) -> str:
    if os.path.exists(config.THANGVIP_PARQUET) and not force:
        print(f"✅ Đã có cache: {config.THANGVIP_PARQUET} (dùng --force để tải lại)")
        return config.THANGVIP_PARQUET

    from datasets import load_dataset
    os.makedirs(config.RAW_DIR, exist_ok=True)
    print("⬇️  Đang tải thangvip/vietnamese-legal-qa ...")
    ds = load_dataset("thangvip/vietnamese-legal-qa", split="train")
    df = ds.to_pandas()
    df.to_parquet(config.THANGVIP_PARQUET)
    print(f"✅ Lưu {len(df)} rows -> {config.THANGVIP_PARQUET}")
    return config.THANGVIP_PARQUET


if __name__ == "__main__":
    force = "--force" in sys.argv
    fetch_thangvip(force=force)
