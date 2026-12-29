import gc
import weakref
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sacrebleu.tokenizers import tokenizer_ja_mecab, tokenizer_ko_mecab


@pytest.mark.parametrize("module, cls, dictionary, size", [
    (tokenizer_ja_mecab, tokenizer_ja_mecab.TokenizerJaMecab, "ipadic", 392126),
    (tokenizer_ko_mecab, tokenizer_ko_mecab.TokenizerKoMecab, "mecab_ko_dic", 811795),
])
def test_mecab_cache_lifetime(monkeypatch, module, cls, dictionary, size):
    tagger = Mock()
    tagger.dictionary_info.return_value = SimpleNamespace(size=size, next=None)
    tagger.parse.return_value = "one two\n"
    monkeypatch.setattr(module, "MeCab", SimpleNamespace(Tagger=lambda args: tagger))
    monkeypatch.setattr(module, dictionary, SimpleNamespace(MECAB_ARGS=""), raising=False)

    tokenizer = cls()
    for _ in range(2):
        assert tokenizer("  input  ") == "one two"
    tagger.parse.assert_called_once_with("input")

    ref = weakref.ref(tokenizer)
    del tokenizer
    gc.collect()
    assert ref() is None
