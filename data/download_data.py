# Chạy trực tiếp scripts/download_data.py
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from scripts.download_data import main

if __name__ == "__main__":
    main()
