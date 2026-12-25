"""Tables for results/recovery.csv and results/label_bias.csv."""
import pandas as pd

from plant import ROOT

pd.set_option("display.width", 200)
d = pd.read_csv(ROOT / "results" / "recovery.csv").sort_values(["damaged", "dataset", "seed"])
for c in ("given", "fixed", "naive"):
    d[f"{c}_off"] = d[c] - d.truth
d["covered"] = (d.low <= d.truth) & (d.truth <= d.high)
n = d.groupby(["damaged", "task"]).size().rename("runs")
means = d.groupby(["damaged", "task"])[["truth", "given", "fixed", "naive"]].mean()
off = d.groupby(["damaged", "task"])[["given_off", "fixed_off", "naive_off"]].agg(["mean", lambda x: x.abs().mean()])
off.columns = [f"{a} {'signed' if b == 'mean' else 'absolute'}" for a, b in off.columns]
per = d.groupby(["damaged", "task", "dataset"])[["truth", "given", "fixed", "naive", "covered", "leak_ticked"]].mean()
b = pd.read_csv(ROOT / "results" / "label_bias.csv")
bias = b.groupby(["task", "rate"])[["dropped", "cv_global", "cv_nested", "tool", "holdout", "naive"]].mean()
text = "\n\n".join([
    "## score recovery, means", means.join(n).join(d.groupby(["damaged", "task"]).covered.mean()).round(3).to_string(),
    "## distance from the truth", off.round(3).to_string(), "## per dataset", per.round(3).to_string(),
    "## change in score from leaving out label suspects", bias.round(4).to_string()])
(ROOT / "results" / "recovery.txt").write_text(text + "\n")
print(text)
