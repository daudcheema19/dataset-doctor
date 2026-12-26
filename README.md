# Dataset doctor

How much of a model's score on your data is real? Give it a CSV and a target column. It trains a model, looks for
target leaks, copied rows, wrong labels and train/test drift, and shows the score as given next to the score after
the fixes you accept. Findings are suspicions with evidence, and you decide which ones hold.

It is a small Python package with a command line, and a page that runs the same package in the browser with
Pyodide, so the data stays on the visitor's device.

Results, failures and method: [WRITEUP.md](WRITEUP.md).

## Command line

```
uv sync
uv run dataset-doctor demo/samples/wine-red.csv --target quality
uv run dataset-doctor train.csv --target y --test test.csv --report report.html --clean cleaned.csv
```

Each finding has an id. `--reject L:column` unticks one, `--accept` ticks one, `--ignore label` unticks a whole kind.
`--json` writes everything. From Python:

```python
from dataset_doctor import examine, read_table
exam = examine(read_table("data.csv"), "target")
exam.findings                  # what was found, why, how sure, which rows and columns
exam.score()                   # with the suggested findings applied
exam.score({"D:0", "L:code"})  # with your own choice
exam.cleaned()["train"]
```

## Browser demo

```
uv run python scripts/build_demo.py       # fills demo/runtime (40 MB: Pyodide, wheels, this package)
uv run python scripts/make_preset.py      # the examined sample the page opens on; needs Chromium
uv run python -m http.server -d demo      # any static file server will do
```

To publish, copy the whole `demo/` folder, including `runtime/`. It makes no requests to other hosts. The file is read in a web worker, and a
content security policy stops both the page and the worker from contacting any other site (there is a test for this).
Files up to 1 GB are accepted; above 100,000 rows a random sample is read (which undercounts copies), and models use up to 2,500 rows.

## Tests

```
uv run pytest                                             # package, about a minute
source scripts/browser_env.sh && uv run pytest -m browser # the page, in Chromium
```

## Reproduce the results

```
uv run python scripts/download.py        # public datasets into data/raw, about 110 MB
uv run python experiments/tune_labels.py 0 1 ; uv run python experiments/merge.py tune_labels
uv run python experiments/tune_duplicates.py
scripts/run_report.sh                    # planted problems, score recovery (about 45 minutes, 3 workers)
scripts/run_famous.sh                    # the 24 public datasets
uv run python experiments/summarise.py report ; uv run python experiments/summarise.py synthetic
uv run python experiments/summarise_recovery.py ; uv run python experiments/details.py ; uv run python experiments/verify_famous.py
```

The dataset lists in `experiments/datasets.py` were committed before any result was seen.

## Data and licences

The code is MIT. `demo/samples` holds four UCI datasets under CC BY 4.0 and one made-up file
([sources](demo/samples/SOURCES.md)). Nothing else is redistributed: other datasets are downloaded by the script, and
their sources and licences are in [DATA.md](DATA.md). Fonts in the demo are under the SIL Open Font License.
