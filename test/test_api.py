# Copyright 2017 Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License"). You may not
# use this file except in compliance with the License. A copy of the License
# is located at
#
#     http://aws.amazon.com/apache2.0/
#
# or in the "license" file accompanying this file. This file is distributed on
# an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either
# express or implied. See the License for the specific language governing
# permissions and limitations under the License.

import subprocess
import sys

import pytest

from sacrebleu.dataset import DATASETS
from sacrebleu.utils import (
    get_available_testsets,
    get_available_testsets_for_langpair,
    get_langpairs_for_testset,
    get_reference_files,
    get_source_file,
)

test_api_get_data = [
    ("wmt19", "de-en", 1, "Schöne Münchnerin 2018: Schöne Münchnerin 2018 in Hvar: Neun Dates", "The Beauty of Munich 2018: the Beauty of Munich 2018 in Hvar: Nine dates"),
    ("mtnt1.1/train", "ja-en", 10, "0歳から100歳の女性が登場する海外のスキンケアCM", "The overseas skin care commercial in which 0 to 100 year old females appear."),
    ("wmt19/google/ar", "en-de", 1, "Welsh AMs worried about 'looking like muppets'", "Walisische Abgeordnete befürchten als ,Idioten’ dazustehen."),
]


@pytest.mark.parametrize("testset, langpair, sentno, source, reference", test_api_get_data)
def test_api_get_source(testset, langpair, sentno, source, reference):
    with open(get_source_file(testset, langpair)) as fh:
        line = fh.readlines()[sentno - 1].strip()
        assert line == source


@pytest.mark.parametrize("testset, langpair, sentno, source, reference", test_api_get_data)
def test_api_get_reference(testset, langpair, sentno, source, reference):
    with open(get_reference_files(testset, langpair)[0]) as fh:
        line = fh.readlines()[sentno - 1].strip()
        assert line == reference


def test_api_get_available_testsets():
    """
    Loop over the datasets directly, and ensure the API function returns
    the test sets found.
    """
    available = get_available_testsets()
    assert isinstance(available, list)
    assert "wmt19" in available
    assert "wmt05" not in available

    for testset in DATASETS:
        assert testset in available
        assert "slashdot_" + testset not in available


def test_api_get_available_testsets_for_langpair():
    """
    Loop over the datasets directly, and ensure the API function returns
    the test sets found.
    """
    available = get_available_testsets_for_langpair('en-it')
    assert isinstance(available, list)
    assert "wmt09" in available
    assert "wmt15" not in available

    available = get_available_testsets_for_langpair('en-fr')
    assert isinstance(available, list)
    assert "wmt11" in available
    assert "mtedx/test" in available
    assert "wmt20" not in available


def test_api_get_langpairs_for_testset():
    """
    Loop over the datasets directly, and ensure the API function
    returns each language pair in each test set.
    """
    for testset in DATASETS:
        available = get_langpairs_for_testset(testset)
        assert isinstance(available, list)
        for langpair in DATASETS[testset].langpairs:
            # skip non-language keys
            if "-" not in langpair:
                assert langpair not in available
            else:
                assert langpair in available
            assert "slashdot_" + langpair not in available


@pytest.mark.parametrize("delta", [-1, 1])
def test_origlang_requires_full_test_set(delta):
    with open(get_reference_files("wmt17", "en-de")[0], encoding="utf-8") as fh:
        lines = fh.readlines()
    translations = lines[1:] if delta < 0 else ["Extra line.\n", *lines]
    result = subprocess.run(
        [sys.executable, "-m", "sacrebleu", "-t", "wmt17", "-l", "en-de",
         "--origlang", "en", "-b"],
        input="".join(translations), encoding="utf-8", capture_output=True, check=False,
    )
    assert result.returncode == 1
    assert not result.stdout
    assert "System and reference streams have different lengths." in result.stderr
