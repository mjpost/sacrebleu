import random

import pytest

import sacrebleu
from sacrebleu.metrics import lib_ter

EPSILON = 1e-3

test_cases = [
    (['aaaa bbbb cccc dddd'], ['aaaa bbbb cccc dddd'], 0),  # perfect match
    (['dddd eeee ffff'], ['aaaa bbbb cccc'], 1),  # no overlap
    ([''], ['a'], 1),  # corner case, empty hypothesis
    (['a'], [''], 1),  # corner case, empty reference
    ([''], [''], 0),  # corner case, both reference and hypothesis empty, we define it as 0.0
    (['d e f g h a b c'], ['a b c d e f g h'], 1 / 8),  # a single shift fixes MT
    (
        [
            'wählen Sie " Bild neu berechnen , " um beim Ändern der Bildgröße Pixel hinzuzufügen oder zu entfernen , damit das Bild ungefähr dieselbe Größe aufweist wie die andere Größe .',
            'wenn Sie alle Aufgaben im aktuellen Dokument aktualisieren möchten , wählen Sie im Menü des Aufgabenbedienfelds die Option " Alle Aufgaben aktualisieren . "',
            'klicken Sie auf der Registerkarte " Optionen " auf die Schaltfläche " Benutzerdefiniert " und geben Sie Werte für " Fehlerkorrektur-Level " und " Y / X-Verhältnis " ein .',
            'Sie können beispielsweise ein Dokument erstellen , das ein Auto über die Bühne enthält .',
            'wählen Sie im Dialogfeld " Neu aus Vorlage " eine Vorlage aus und klicken Sie auf " Neu . "',
        ],
        [
            'wählen Sie " Bild neu berechnen , " um beim Ändern der Bildgröße Pixel hinzuzufügen oder zu entfernen , damit die Darstellung des Bildes in einer anderen Größe beibehalten wird .',
            'wenn Sie alle Aufgaben im aktuellen Dokument aktualisieren möchten , wählen Sie im Menü des Aufgabenbedienfelds die Option " Alle Aufgaben aktualisieren . "',
            'klicken Sie auf der Registerkarte " Optionen " auf die Schaltfläche " Benutzerdefiniert " und geben Sie für " Fehlerkorrektur-Level " und " Y / X-Verhältnis " niedrigere Werte ein .',
            'Sie können beispielsweise ein Dokument erstellen , das ein Auto enthalt , das sich über die Bühne bewegt .',
            'wählen Sie im Dialogfeld " Neu aus Vorlage " eine Vorlage aus und klicken Sie auf " Neu . "',
        ],
        0.136  # realistic example from WMT dev data (2019)
    ),
]


@pytest.mark.parametrize("hypotheses, references, expected_score", test_cases)
def test_ter(hypotheses, references, expected_score):
    metric = sacrebleu.metrics.TER()
    score = metric.corpus_score(hypotheses, [references]).score
    assert abs(score - 100 * expected_score) < EPSILON


def _full_edit_distance(words_hyp, words_ref):
    """Edit distance from the whole matrix, without any shortcuts."""
    row = list(range(len(words_ref) + 1))
    for i, word_hyp in enumerate(words_hyp, 1):
        prev, row = row, [i]
        for j, word_ref in enumerate(words_ref, 1):
            row.append(min(prev[j] + 1, row[-1] + 1, prev[j - 1] + (word_hyp != word_ref)))
    return row[-1]


def _random_pairs(n_pairs):
    rng = random.Random(1)
    for _ in range(n_pairs):
        vocab = [str(i) for i in range(rng.choice([2, 5, 30]))]
        # longer than 64 words as well, to go past one machine word
        ref = rng.choices(vocab, k=rng.choice([1, 2, 7, 20, 80]))
        if rng.random() < 0.5:
            # swap two parts, so that shifts help
            cut = rng.randrange(len(ref) + 1)
            hyp = ref[cut:] + ref[:cut] + rng.choices(vocab, k=rng.randrange(3))
        else:
            hyp = rng.choices(vocab, k=rng.choice([1, 2, 7, 20, 80]))
        yield hyp, ref


# a narrow beam often finds a higher distance than the true one
@pytest.mark.parametrize("beam_width", [4, 25])
def test_ter_edit_distances_agree(monkeypatch, beam_width):
    monkeypatch.setattr(lib_ter, "_BEAM_WIDTH", beam_width)
    for hyp, ref in _random_pairs(300):
        fast_ed = lib_ter.BitParallelEditDistance(ref)
        distance = fast_ed(hyp)
        beam_distance = lib_ter.BeamEditDistance(ref)(hyp)[0]

        assert distance == _full_edit_distance(hyp, ref)
        assert fast_ed(hyp) == distance  # from the cache
        assert distance <= beam_distance
        if fast_ed.equals_beam_search(distance, len(hyp)):
            assert distance == beam_distance


@pytest.mark.parametrize("beam_width", [4, 25])
def test_ter_same_edits_with_beam_search_only(monkeypatch, beam_width):
    monkeypatch.setattr(lib_ter, "_BEAM_WIDTH", beam_width)
    pairs = list(_random_pairs(40))
    edits = [lib_ter.translation_edit_rate(hyp, ref) for hyp, ref in pairs]

    # never trust the fast distance: score every shift with beam search
    class BeamOnly:
        def __init__(self, words_ref):
            self._cached_ed = lib_ter.BeamEditDistance(words_ref)

        def __call__(self, words_hyp):
            return self._cached_ed(words_hyp)[0]

        def equals_beam_search(self, distance, n_words_hyp):
            return True

    monkeypatch.setattr(lib_ter, "BitParallelEditDistance", BeamOnly)
    assert edits == [lib_ter.translation_edit_rate(hyp, ref) for hyp, ref in pairs]
