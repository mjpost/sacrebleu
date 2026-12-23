import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    ("test_set", "langpair", "message"),
    [
        ("not-a-test-set", None, "Unknown test set 'not-a-test-set'"),
        ("wmt14", "xx-yy", "No such language pair 'xx-yy'"),
    ],
)
def test_list_rejects_unknown_dataset_options(test_set, langpair, message):
    command = [sys.executable, "-m", "sacrebleu", "--list", "-t", test_set]
    if langpair is not None:
        command += ["-l", langpair]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 1
    assert message in result.stderr
    assert "Traceback" not in result.stderr


def test_list_valid_language_pair():
    result = subprocess.run(
        [sys.executable, "-m", "sacrebleu", "--list", "-t", "wmt14", "-l", "en-de"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert result.stdout.startswith("en-de: src, ref")
