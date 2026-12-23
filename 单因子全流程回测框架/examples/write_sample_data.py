# -*- coding: utf-8 -*-
"""重新生成 data/sample 合成示例。"""

from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.sample_data import dump_sample_data_dir, make_sample_market_data


def write_panel(panel, path):
    out = panel.copy()
    out.index = pd.to_datetime(out.index).strftime("%Y-%m-%d")
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, encoding="utf-8-sig")


def main():
    sample_dir = ROOT / "data" / "sample"
    dump_sample_data_dir(sample_dir)
    data = make_sample_market_data()
    write_panel(data.volume, sample_dir / "volume.csv")
    write_panel(data.shares_outstanding, sample_dir / "shares_outstanding.csv")
    write_panel(data.listing_days, sample_dir / "listing_days.csv")
    for name, panel in (data.fundamental_descriptors or {}).items():
        write_panel(panel, sample_dir / "fields" / f"{name}.csv")
    print(sample_dir)


if __name__ == "__main__":
    main()
