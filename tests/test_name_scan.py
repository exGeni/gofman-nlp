"""name_scan.py on synthetic names only (no name from the corpus appears here)."""
import subprocess

import pytest

import name_scan as ns

FAKE = {"заболотников": "triplets"}  # an invented surname


@pytest.fixture(scope="module")
def lem():
    return ns.Lemmer()


def test_fails_closed_without_sources(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ns, "DATA", tmp_path / "data")
    monkeypatch.setattr(ns, "CACHE", tmp_path / "data" / "names_cache.local.txt")
    f = tmp_path / "doc.md"
    f.write_text("текст без имён\n", encoding="utf-8")
    assert ns.main([str(f)]) == 1
    assert "NAME_SCAN_NO_SOURCES" in capsys.readouterr().err
    assert ns.main(["--allow-empty", str(f)]) == 0


def test_matches_case_forms_case_insensitively(lem):
    hits = ns.scan([("a.md", "мы видели заболотникова вчера\nчисто\n".encode())], lem, FAKE, set())
    assert hits and hits[0].startswith("a.md:1: заболотникова (заболотников, triplets)")
    assert ns.scan([("a.md", "Заболотникову сказали".encode())], lem, FAKE, set())
    assert not ns.scan([("a.md", "заболотникова".encode())], lem, FAKE, {"заболотников"})


def test_scans_the_staged_blob_not_the_working_tree(tmp_path, monkeypatch, lem):
    repo = tmp_path / "repo"
    (repo / "docs").mkdir(parents=True)
    run = lambda *a: subprocess.run(["git", *a], cwd=repo, check=True, capture_output=True)
    run("init", "-q")
    f = repo / "docs" / "x.md"
    f.write_text("здесь Заболотников\n", encoding="utf-8")
    run("add", "docs/x.md")
    f.write_text("здесь никого\n", encoding="utf-8")  # cleaned in the tree, not in the index
    monkeypatch.setattr(ns, "ROOT", repo)
    items = ns.staged()
    assert [n for n, _ in items] == ["docs/x.md"]
    assert ns.scan(items, lem, FAKE, set())


def test_git_error_fails_closed(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ns, "ROOT", tmp_path)  # not a repository
    assert ns.main([]) == 1
    assert "NAME_SCAN_ERROR" in capsys.readouterr().err
