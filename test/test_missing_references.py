import pytest

from sacrebleu.metrics import BLEU, CHRF, TER


HYPOTHESES = ["alpha beta gamma delta", "one two three four"]


@pytest.mark.parametrize("metric", [BLEU, CHRF, TER])
@pytest.mark.parametrize("cached", [False, True], ids=["explicit", "cached"])
def test_all_references_missing_for_segment(metric, cached):
    references = [[HYPOTHESES[0], None], [None, None]]
    with pytest.raises(ValueError, match=r"Segment 2 has no references"):
        if cached:
            metric(references=references)
        else:
            metric().corpus_score(HYPOTHESES, references)


@pytest.mark.parametrize("metric", [BLEU, CHRF, TER])
def test_all_references_missing_for_sentence(metric):
    with pytest.raises(ValueError, match=r"Segment 1 has no references"):
        metric().sentence_score(HYPOTHESES[0], [None, None])


@pytest.mark.parametrize(
    "metric,mixed_expected,empty_expected",
    [(BLEU, 100.0, 50.0), (CHRF, 100.0, 100.0), (TER, 0.0, 100.0)],
)
def test_missing_references_and_empty_strings(metric, mixed_expected, empty_expected):
    for second_reference, expected in [
        (HYPOTHESES[1], mixed_expected),
        ("", empty_expected),
    ]:
        # The second segment has one absent reference but is still scorable,
        # including when its only present reference is an empty sentence.
        references = [[HYPOTHESES[0], None], [None, second_reference]]

        explicit = metric()
        cached = metric(references=references)
        assert explicit.corpus_score(HYPOTHESES, references).score == pytest.approx(
            expected
        )
        assert cached.corpus_score(HYPOTHESES, None).score == pytest.approx(expected)
        assert explicit.get_signature().format() == cached.get_signature().format()
        assert explicit.num_refs == cached.num_refs == 1
