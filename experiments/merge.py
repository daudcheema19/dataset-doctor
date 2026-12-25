"""Join the per-worker files results/<name>_<i>.csv into results/<name>.csv."""
import re
import sys

import pandas as pd

from plant import ROOT

for name in sys.argv[1:]:
    parts = [p for p in (ROOT / "results").glob(f"{name}_*.csv") if re.fullmatch(rf"{name}_\d+\.csv", p.name)]
    if parts:
        pd.concat(map(pd.read_csv, sorted(parts))).to_csv(ROOT / "results" / f"{name}.csv", index=False)
        [p.unlink() for p in parts]
