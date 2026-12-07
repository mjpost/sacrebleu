import subprocess
import sys

from sacrebleu.dataset import DATASETS


def _cite(test_sets: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "sacrebleu", "--no-color", "--cite", "-t", test_sets],
        capture_output=True,
        text=True,
        check=False,
    )


def test_cite_prints_registered_bibtex() -> None:
    result = _cite("wmt17")
    assert result.returncode == 0, result.stderr
    citation = DATASETS["wmt17"].citation
    assert citation
    assert result.stdout.strip() == citation.strip()


def test_cite_skips_datasets_without_a_citation() -> None:
    result = _cite("wmt24,wmt17")
    assert result.returncode == 0, result.stderr
    assert "No citation found for wmt24" in result.stderr
    citation = DATASETS["wmt17"].citation
    assert citation
    assert result.stdout.strip() == citation.strip()


def test_cite_rejects_unknown_datasets_without_a_traceback() -> None:
    result = _cite("not-a-test-set")
    assert result.returncode == 1
    assert "Unknown test set 'not-a-test-set'" in result.stderr
    assert "Traceback" not in result.stderr
