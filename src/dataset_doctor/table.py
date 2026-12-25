"""Read messy CSV files into a text table plus a typed table."""
from __future__ import annotations

import csv
import io
import re
import warnings
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

MISSING = {"", "?", "na", "n/a", "nan", "null", "none", "-", "--", ".", "#n/a", "#value!", "missing", "unknown?"}
BINARY = {b"PK\x03\x04": "an Excel or zip file", b"PAR1": "a Parquet file", b"%PDF": "a PDF",
          b"\xd0\xcf\x11\xe0": "an old Excel file", b"\x1f\x8b": "a gzip file", b"\x89PNG": "an image"}
NUMBER_JUNK = re.compile(r"[,\s$€£%]")
DATE_LIKE = re.compile(r"^\s*\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}([ T]\d{1,2}:\d{2}(:\d{2}(\.\d+)?)?)?")


class DoctorError(ValueError):
    """A problem with the input that the user can act on."""


@dataclass
class Table:
    text: pd.DataFrame  # cells exactly as in the file (stripped)
    data: pd.DataFrame  # numbers as float, everything else as object, missing as NaN
    row_numbers: np.ndarray  # 1-based data row in the file
    notes: list[str] = field(default_factory=list)
    total_rows: int = 0


def _decode_name(head: bytes) -> str:
    if head[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return "utf-16"
    if head[:3] == b"\xef\xbb\xbf":
        return "utf-8-sig"
    try:
        head[: max(1, len(head) - 4)].decode("utf-8")
        return "utf-8"
    except UnicodeDecodeError as e:
        # a cut multi-byte character at the very end is fine
        return "utf-8" if e.start > len(head) - 8 else "cp1252"


def _is_number(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


def _layout(sample: str) -> tuple[str, int, bool, int]:
    """Return delimiter, lines to skip, whether there is a header, and the column count."""
    lines = [ln for ln in sample.splitlines()][:200]
    best = None
    for delim in (",", ";", "\t", "|"):
        rows = list(csv.reader(lines, delimiter=delim))
        widths = Counter(len(r) for r in rows if r)
        if not widths:
            continue
        width, count = max(widths.items(), key=lambda kv: (kv[1] * (kv[0] > 1), kv[0]))
        score = (width > 1) * count / len(rows)
        if best is None or (score, width) > best[:2]:
            best = (score, width, delim, rows)
    if best is None:
        raise DoctorError("The file is empty.")
    _, width, delim, rows = best
    if width < 2:
        # Whitespace-separated files are common in older archives.
        if sum(len(ln.split()) > 2 for ln in lines) > 0.9 * len(lines) and not any('"' in ln for ln in lines):
            rows, delim = [ln.split() for ln in lines], r"\s+"
            width = Counter(len(r) for r in rows).most_common(1)[0][0]
        else:
            raise DoctorError("Only one column was found. The file needs at least one feature column and a target "
                              "column, separated by commas, semicolons, tabs or pipes.")
    skip = 0
    for r in rows:
        if len(r) == width:
            break
        skip += 1
    if skip > 20:
        skip = 0
    first = [c.strip() for c in rows[skip]]
    body = [r for r in rows[skip + 1:] if len(r) == width]
    header = not any(_is_number(c) for c in first if c)
    if header and body:
        # All-text first row over all-text data: a header unless its cells also occur as values below.
        seen = [{r[j].strip() for r in body} for j in range(width)]
        repeats = sum(first[j] in seen[j] for j in range(width) if first[j])
        header = repeats < max(1, 0.5 * width)
    return delim, skip, header, width


def read_table(source, max_rows: int = 200_000, seed: int = 0) -> Table:
    """Read a path or bytes. Files with more than max_rows rows are sampled uniformly at random."""
    opener = (lambda: io.BytesIO(source)) if isinstance(source, (bytes, bytearray)) else (lambda: open(Path(source), "rb"))
    with opener() as f:
        head = f.read(1 << 18)
        f.seek(0, 2)
        size = f.tell()
    if not head.strip():
        raise DoctorError("The file is empty.")
    for magic, what in BINARY.items():
        if head.startswith(magic):
            raise DoctorError(f"This looks like {what}, not a CSV. Export it as CSV first.")
    enc = _decode_name(head)
    if enc != "utf-16" and b"\x00" in head:
        raise DoctorError("This looks like a binary file, not a CSV.")
    sample = head.decode(enc, errors="replace")
    if size > len(head):
        sample = sample[: sample.rfind("\n")]
    delim, skip, header, width = _layout(sample)
    if width > 5000:
        raise DoctorError(f"The file has {width} columns; the limit is 5000.")
    notes = []
    if enc == "cp1252":
        notes.append("The file is not UTF-8; it was read as Windows-1252.")
    if skip:
        notes.append(f"Skipped {skip} line(s) above the table.")
    if not header:
        notes.append("No header row was found, so columns are named col_1, col_2, ...")
    kw = dict(sep=delim, dtype=str, keep_default_na=False, na_filter=False, encoding=enc, encoding_errors="replace",
              skiprows=skip, header=0 if header else None, on_bad_lines="warn", skipinitialspace=True,
              skip_blank_lines=True, index_col=False)
    rng = np.random.default_rng(seed)
    kept, keys, total = [], [], 0
    with warnings.catch_warnings(record=True) as caught, opener() as f:
        warnings.simplefilter("always")
        try:
            for chunk in pd.read_csv(f, chunksize=50_000, **kw):
                key = rng.random(len(chunk))
                chunk.index = np.arange(total, total + len(chunk))
                total += len(chunk)
                kept.append(chunk)
                keys.append(key)
                if sum(map(len, kept)) > 2 * max_rows:
                    kept, keys = _thin(kept, keys, max_rows)
        except (pd.errors.ParserError, csv.Error) as e:
            raise DoctorError(f"The file could not be parsed as a table: {e}") from None
        except pd.errors.EmptyDataError:
            raise DoctorError("The file is empty.") from None
    if not kept or total == 0:
        raise DoctorError("The file has a header but no rows.")
    if total > max_rows:
        kept, keys = _thin(kept, keys, max_rows)
        notes.append(f"The file has {total:,} rows; a random {max_rows:,} were read, so copied rows are undercounted.")
    text = pd.concat(kept)
    bad = sum(str(w.message).count("Skipping line") for w in caught)
    if bad:
        notes.append(f"Skipped {bad} line(s) with the wrong number of fields.")
    text.columns = ([str(c).strip() or f"col_{i + 1}" for i, c in enumerate(text.columns)] if header
                    else [f"col_{i + 1}" for i in range(text.shape[1])])
    text.columns = _unique(list(text.columns))
    text = text.apply(lambda s: s.fillna("").astype(str).str.strip()).astype(object)
    missing = text.apply(lambda s: s.str.lower().isin(MISSING))
    empty_rows = missing.all(axis=1)
    if empty_rows.any():
        notes.append(f"Dropped {int(empty_rows.sum())} empty row(s).")
        text, missing = text[~empty_rows], missing[~empty_rows]
    empty_cols = list(text.columns[missing.all(axis=0)])
    if empty_cols:
        notes.append("Ignored empty column(s): " + ", ".join(empty_cols[:10]) + ("..." if len(empty_cols) > 10 else ""))
        text, missing = text.drop(columns=empty_cols), missing.drop(columns=empty_cols)
    if text.shape[1] < 2:
        raise DoctorError("Only one usable column was found.")
    rows = text.index.to_numpy() + 1
    text, missing = text.reset_index(drop=True), missing.reset_index(drop=True)
    data = pd.DataFrame({c: _typed(text[c], missing[c], c, notes) for c in text.columns})
    return Table(text, data, rows, notes, total)


def _thin(kept, keys, m):
    key = np.concatenate(keys)
    df = pd.concat(kept)
    pick = np.sort(np.argpartition(key, m)[:m]) if len(key) > m else np.arange(len(key))
    return [df.iloc[pick]], [key[pick]]


def _unique(names: list[str]) -> list[str]:
    seen, out = set(), []
    for n in names:
        base, k = n, 1
        while n in seen:
            n = f"{base}_{k}"
            k += 1
        seen.add(n)
        out.append(n)
    return out


def _typed(s: pd.Series, missing: pd.Series, name: str, notes: list[str]) -> pd.Series:
    present = s[~missing]
    num = pd.to_numeric(present, errors="coerce")
    if num.notna().mean() < 0.95:
        num2 = pd.to_numeric(present.str.replace(NUMBER_JUNK, "", regex=True), errors="coerce")
        if num2.notna().mean() >= 0.95 and not present.head(500).str.match(DATE_LIKE).any():
            num = num2
    if num.notna().mean() >= 0.95:
        lost = present[num.isna()]
        if len(lost):
            notes.append(f"{name}: {len(lost)} value(s) that are not numbers were treated as missing "
                         f"(for example '{lost.iloc[0][:30]}').")
        num = num.astype(float).replace([np.inf, -np.inf], np.nan)
        return num.reindex(s.index)
    head = present.head(500)
    if head.str.match(DATE_LIKE).mean() > 0.95:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dates = pd.to_datetime(present, errors="coerce", format="mixed")
        if dates.notna().mean() >= 0.95:
            days = (dates - pd.Timestamp("1970-01-01")) / pd.Timedelta(days=1)
            notes.append(f"{name}: read as dates.")
            return days.astype(float).reindex(s.index)
    out = s.astype(object).copy()
    out[missing] = np.nan
    return out


def from_frame(df: pd.DataFrame) -> Table:
    """Wrap a DataFrame (used by the experiments and by Python callers)."""
    df = df.reset_index(drop=True)
    df.columns = [str(c) for c in df.columns]
    data, text = {}, {}
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_numeric_dtype(s) and not isinstance(s.dtype, pd.CategoricalDtype):
            data[c] = s.astype(float).replace([np.inf, -np.inf], np.nan)
            text[c] = s.map(lambda v: "" if pd.isna(v) else f"{v:g}" if isinstance(v, float) and v == int(v) and abs(v) < 1e15
                            else str(v)).astype(object)
        else:
            obj = s.astype(object)
            data[c] = obj.where(obj.notna(), np.nan).map(lambda v: v if isinstance(v, float) and np.isnan(v) else str(v)).astype(object)
            text[c] = obj.map(lambda v: "" if pd.isna(v) else str(v)).astype(object)
    return Table(pd.DataFrame(text), pd.DataFrame(data), np.arange(len(df)) + 1, [], len(df))
