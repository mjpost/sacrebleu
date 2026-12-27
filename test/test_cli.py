import json
import subprocess
import sys

import pytest


@pytest.fixture
def score_only(tmp_path, monkeypatch):
    monkeypatch.delenv("SACREBLEU_FORMAT", raising=False)
    ref = tmp_path / "ref.txt"
    ref.write_text("a b c d e\n", encoding="utf-8")

    def run(*options):
        return subprocess.check_output(
            [sys.executable, "-m", "sacrebleu", str(ref), "-b", "--no-color", *options],
            input="a b c d x\n",
            encoding="utf-8",
        )

    return run


@pytest.mark.parametrize("metrics", [["ter"], ["bleu", "ter"]])
def test_score_only_json_with_confidence(score_only, metrics):
    result = json.loads(score_only("-m", *metrics, "--confidence"))
    if len(metrics) > 1:
        assert [item["name"] for item in result] == ["BLEU", "TER"]
        result = result[1]
    assert result["score"] == result["confidence_mean"] == 20.0
    assert result["confidence_var"] == 0.0


def test_score_only_output(score_only):
    assert score_only("-m", "ter") == "20.0\n"
    assert score_only("-m", "ter", "--confidence", "-f", "text") == "20.0 (μ = 20.0 ± 0.0)\n"
