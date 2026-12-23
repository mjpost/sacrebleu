from types import SimpleNamespace

import pytest

from sacrebleu import utils
from sacrebleu.metrics import TER


@pytest.mark.parametrize("origlang", ["en", "non-en"])
def test_detail_uses_the_entire_origlang_filter(monkeypatch, capsys, origlang):
    args = SimpleNamespace(width=2, origlang=origlang, test_set="local",
                           langpair="en-de", subset=None)
    calls = []

    def filter_subset(streams, test_set, langpair, language, subset):
        calls.append(language)
        return streams if language == origlang else [[], []]

    monkeypatch.setattr(utils, "filter_subset", filter_subset)
    monkeypatch.setattr(utils, "get_available_subsets", lambda *args: [])
    utils.print_subset_results({"TER": TER()}, ["Hallo"], [["Hallo"]], args)

    assert calls == [origlang]
    assert f"origlang={origlang} domain=ALL" in capsys.readouterr().out
