import numpy as np
import pytest

from dataset_doctor import DoctorError, read_table


def body(n=30, sep=","):
    return "\n".join(sep.join([str(i), f"{i * 1.5}", "xyz"[i % 3]]) for i in range(n))


@pytest.mark.parametrize("sep", [",", ";", "\t", "|"])
def test_delimiters(sep):
    t = read_table((sep.join(["a", "b", "c"]) + "\n" + body(sep=sep)).encode())
    assert list(t.data.columns) == ["a", "b", "c"]
    assert t.data.a.dtype == float and t.data.c.dtype == object and len(t.data) == 30


def test_no_header_numbers():
    t = read_table(body().encode())
    assert list(t.data.columns) == ["col_1", "col_2", "col_3"] and len(t.data) == 30


def test_no_header_text():
    t = read_table("\n".join(["a,x", "b,y", "a,y"] * 10).encode())
    assert list(t.data.columns) == ["col_1", "col_2"] and len(t.data) == 30


def test_preamble_missing_money_bad_lines_empty_and_duplicate_columns():
    rows = "\n".join(f'"$1,{i:03d}",?,{i % 2},,{i}' for i in range(40))
    t = read_table(("Exported by Tool\n\nprice,note,y,blank,y\n" + rows + "\n1,2,3,4,5,6,7\n,,,,\n").encode())
    assert list(t.data.columns) == ["price", "y", "y.1"] or list(t.data.columns) == ["price", "y", "y_1"]
    assert t.data.price.iloc[3] == 1003
    assert len(t.data) == 40
    assert any("wrong number of fields" in n for n in t.notes) and any("empty column" in n for n in t.notes)


def test_encodings():
    text = "naïve,b\n" + "\n".join(f"é{i % 3},{i}" for i in range(30))
    for enc in ("utf-8", "utf-8-sig", "cp1252", "utf-16"):
        t = read_table(text.encode(enc))
        assert t.data.columns[0] == "naïve" and t.data.iloc[0, 0] == "é0"


def test_dates_and_stray_text_in_numbers():
    t = read_table(("d,v\n" + "\n".join(f"2024-01-{i % 28 + 1:02d},{'oops' if i == 5 else i}" for i in range(60))).encode())
    assert t.data.d.dtype == float and np.isnan(t.data.v.iloc[5])


def test_sampling_is_uniform_and_reports_total():
    t = read_table(("a,b\n" + "\n".join(f"{i},1" for i in range(120_000))).encode(), max_rows=1000)
    assert len(t.data) == 1000 and t.total_rows == 120_000
    assert abs(t.data.a.mean() - 60_000) < 4000


@pytest.mark.parametrize("blob,msg", [
    (b"", "empty"), (b"  \n\n", "empty"), (b"PK\x03\x04rest", "Excel"), (b"a,b\n", "no rows"), (b"hello\nworld\n", "one column"),
    (b"a,b\x00\x01\n1,2\n", "binary")])
def test_friendly_errors(blob, msg):
    with pytest.raises(DoctorError, match=msg):
        read_table(blob)
