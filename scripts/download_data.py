from __future__ import annotations

import os
import sys
import time
from pathlib import Path
import urllib.request

# Đảm bảo root project nằm trong sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.data_loader.conll_dataset import read_conll


BASE_URL = "https://raw.githubusercontent.com/VinAIResearch/PhoNER_COVID19/main/data"

FILES = {
    "word": {
        "train": f"{BASE_URL}/word/train_word.conll",
        "dev": f"{BASE_URL}/word/dev_word.conll",
        "test": f"{BASE_URL}/word/test_word.conll",
    },
    "syllable": {
        "train": f"{BASE_URL}/syllable/train_syllable.conll",
        "dev": f"{BASE_URL}/syllable/dev_syllable.conll",
        "test": f"{BASE_URL}/syllable/test_syllable.conll",
    },
}


def download_with_retry(url: str, dest_path: Path, max_retries: int = 3) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size > 0:
        print(f"  [Đã có] {dest_path.name}")
        return

    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    for attempt in range(1, max_retries + 1):
        try:
            print(f"  [Tải {attempt}/{max_retries}] {url} -> {dest_path}...")
            with urllib.request.urlopen(req, timeout=30) as resp, open(dest_path, "wb") as f:
                f.write(resp.read())
            print(f"  -> Hoàn tất: {dest_path.stat().st_size / 1024:.1f} KB")
            return
        except Exception as e:
            print(f"  Lỗi khi tải (lần {attempt}): {e}")
            if attempt < max_retries:
                time.sleep(2)
            else:
                raise


def process_conll_file(raw_path: Path, out_path: Path) -> int:
    """Đọc raw CoNLL, chuẩn hóa NFC, chuyển IOB2, và ghi file chuẩn."""
    sentences = read_conll(raw_path, token_col=0, tag_col=-1, to_iob2=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for tokens, tags in sentences:
            for tok, tag in zip(tokens, tags):
                f.write(f"{tok}\t{tag}\n")
            f.write("\n")
    return len(sentences)


def main():
    raw_dir = ROOT_DIR / "data" / "raw" / "phoner_covid19"
    proc_dir = ROOT_DIR / "data" / "processed"

    print("=== BẮT ĐẦU TẢI DỮ LIỆU PHONER_COVID19 ===")
    for level, splits in FILES.items():
        print(f"\n--- Xử lý cấp độ: {level} ---")
        for split, url in splits.items():
            raw_file = raw_dir / level / f"{split}.conll"
            download_with_retry(url, raw_file)

            out_file = proc_dir / level / f"{split}.conll"
            n_sents = process_conll_file(raw_file, out_file)
            print(f"  -> Xuất file chuẩn: {out_file.relative_to(ROOT_DIR)} ({n_sents} câu)")

    print("\n✅ Hoàn tất tải và tiền xử lý dữ liệu.")


if __name__ == "__main__":
    main()
