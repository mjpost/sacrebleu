import sys
from unittest.mock import patch

import pytest

from sacrebleu import sacrebleu as cli


@pytest.mark.parametrize("order", ["one,two", "two,one"])
def test_combine_test_sets_with_different_reference_counts(tmp_path, monkeypatch, capsys, order):
    files = {}
    for name, translations in {"one": ["red"], "two": ["blue", "green"]}.items():
        files[name] = []
        for index, translation in enumerate(translations):
            path = tmp_path / f"{name}-{index}.txt"
            path.write_text(translation + "\n")
            files[name].append(str(path))
    hypotheses = tmp_path / "hyp.txt"
    hypotheses.write_text("red\ngreen\n" if order == "one,two" else "green\nred\n")

    monkeypatch.setattr(cli, "DATASETS", files)
    monkeypatch.setattr(cli, "get_langpairs_for_testset", lambda name: ["de-en"])
    monkeypatch.setattr(cli, "get_reference_files", lambda name, pair: files[name])
    monkeypatch.setattr(sys, "argv", [
        "sacrebleu", "-t", order, "-l", "de-en", "-i", str(hypotheses),
        "-m", "ter", "-b", "--no-color",
    ])
    # Keep pytest's captured streams when the CLI sets up UTF-8 I/O.
    with patch.object(cli, "sys", exit=sys.exit):
        with patch.object(cli, "open", side_effect=[sys.stdin, sys.stdout], create=True):
            cli.main()
    assert float(capsys.readouterr().out) == 0.0
