# -*- coding: utf-8 -*-
"""生成 data/sample 合成示例。仓库不预存这些 CSV。"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.sample_data import dump_sample_data_dir


def main():
    sample_dir = ROOT / "data" / "sample"
    dump_sample_data_dir(sample_dir)
    print(sample_dir)


if __name__ == "__main__":
    main()
