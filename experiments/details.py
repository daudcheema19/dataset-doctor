"""Per-dataset details quoted in the write-up. Writes results/details.txt."""
import pandas as pd

from plant import ROOT

pd.set_option("display.width", 200)
d = pd.read_json(ROOT / "results" / "planted_report.jsonl", lines=True)
D = d[d.kind == "duplicate"].copy()
D["share"] = D.found / D.planted
L = d[d.kind == "leakage"].copy()
L["caught"] = L.level.isin(["strong", "likely"])
Y = d[(d.kind == "label") & (d.rate == 0.05)].copy()
Y["found_share"], Y["precision"] = Y.found / Y.planted, Y.found / (Y.found + Y.false_rows)
r = pd.read_csv(ROOT / "results" / "recovery.csv")
r = r[r.damaged]
for c in ("given", "fixed", "naive"):
    r[c] = (r[c] - r.truth).abs()
rows = {"all": r, "leak ticked": r[r.leak_ticked], "leak missed": r[~r.leak_ticked], "without nursery and cmc": r[~r.dataset.isin(["nursery", "cmc"])]}
big = lambda lo: L[L.inflation >= lo]  # noqa: E731
text = "\n\n".join([
    "## copies found, share by dataset", D.groupby(["dataset", "how"]).share.mean().unstack().round(2).to_string(),
    "## leaks caught, by how much they add to the score",
    "\n".join(f"adds {lo:.2f} or more: {big(lo).caught.mean():.0%} of {len(big(lo))}" for lo in (0.05, 0.15)),
    big(0.05).groupby("dataset").agg(runs=("caught", "size"), caught=("caught", "mean"), honest_score=("honest", "mean")).round(2).to_string(),
    "## labels, 5% planted", Y.groupby("dataset")[["found_share", "precision"]].mean().round(2).to_string(),
    "## score recovery, absolute distance from the truth",
    pd.DataFrame({k: {"runs": len(g), **{f"{c} {s}": getattr(g[c], s)() for c in ("given", "fixed", "naive") for s in ("mean", "median")}}
                  for k, g in rows.items()}).T.round(3).to_string()])
(ROOT / "results" / "details.txt").write_text(text + "\n")
print(text)
