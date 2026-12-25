"""Build the demo's sample files from data/raw. Sources and licences: demo/samples/SOURCES.md."""
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import plant  # noqa: E402

RAW, OUT = ROOT / "data" / "raw", ROOT / "demo" / "samples"
OUT.mkdir(parents=True, exist_ok=True)

with zipfile.ZipFile(RAW / "uci_222" / "bank.zip") as z:
    pd.read_csv(io.BytesIO(z.read("bank.csv")), sep=";").to_csv(OUT / "bank.csv", index=False)
pd.read_csv(RAW / "uci_186" / "winequality-red.csv", sep=";").to_csv(OUT / "wine-red.csv", index=False)
day = pd.read_csv(RAW / "uci_275" / "day.csv")
day[day.yr == 0].to_csv(OUT / "bikes-2011.csv", index=False)
day[day.yr == 1].to_csv(OUT / "bikes-2012.csv", index=False)
names = "buying maint doors persons lug_boot safety class".split()
pd.read_csv(RAW / "uci_19" / "car.data", names=names).to_csv(OUT / "cars.csv", index=False)

# Made-up data with known faults: a leak, 15% copies, 6% wrong labels.
rng = np.random.default_rng(7)
df = plant.synthetic(6, rows=1000)
df = df.rename(columns={f"x{i}": f"reading_{i + 1}" for i in range(12)}).rename(columns={"y": "outcome"}).round(3)
df["outcome"] = df.outcome.map({"c0": "pass", "c1": "fail"})
df, bad = plant.flip(df, "outcome", "classification", 0.06, rng)
df = plant.leak(df, "outcome", "classification", 0.12, rng).rename(columns={"planted_leak": "inspector_code"})
df, _ = plant.copies(df, "outcome", 0.15, rng)
df.to_csv(OUT / "planted.csv", index=False)
for p in sorted(OUT.glob("*.csv")):
    print(p.name, f"{p.stat().st_size / 1e3:.0f} kB")
