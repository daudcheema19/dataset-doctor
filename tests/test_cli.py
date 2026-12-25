import json

from dataset_doctor.cli import main


def write(p, n=120, leak=False):
    lines = ["a,b,leak,y"]
    for i in range(n):
        y = "yes" if (i * 7919) % 97 > 48 else "no"
        lines.append(f"{(i * 7919) % 97 + (i % 5) * 9},{i % 11},{y if leak else i % 3},{y}")
    p.write_text("\n".join(lines))
    return str(p)


def test_cli_writes_everything(tmp_path, capsys):
    src = write(tmp_path / "d.csv", leak=True)
    out = [tmp_path / n for n in ("r.html", "r.json", "c.csv")]
    assert main([src, "--target", "y", "--report", str(out[0]), "--json", str(out[1]), "--clean", str(out[2])]) == 0
    assert "as given" in capsys.readouterr().out
    assert "Shapley" in out[0].read_text()
    d = json.loads(out[1].read_text())
    assert any(f["id"] == "L:leak" and f["accepted"] for f in d["findings"])
    assert "leak" not in out[2].read_text().splitlines()[0]
    assert main([src, "--target", "y", "--reject", "L:leak"]) == 0


def test_cli_reports_errors_plainly(tmp_path, capsys):
    assert main([write(tmp_path / "d.csv"), "--target", "nope"]) == 2
    assert "no column called 'nope'" in capsys.readouterr().err
    assert main([str(tmp_path / "missing.csv"), "--target", "y"]) == 2


def test_html_escapes(tmp_path):
    from dataset_doctor import examine, read_table
    from dataset_doctor.report import html
    p = tmp_path / "x.csv"
    p.write_text("<script>x</script>,y\n" + "\n".join(f"{i % 2},{i % 2}" for i in range(80)))
    assert "<script>" not in html(examine(read_table(p), "y"))
