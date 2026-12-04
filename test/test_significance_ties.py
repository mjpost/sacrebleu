from itertools import product

import numpy as np
import pytest

from sacrebleu.metrics import BLEU, CHRF, TER
from sacrebleu.significance import PairedTest, _compute_p_value


@pytest.mark.parametrize('name, metric_cls', [('BLEU', BLEU), ('chrF2', CHRF), ('TER', TER)])
@pytest.mark.parametrize('test_type', ['ar', 'bs'])
@pytest.mark.parametrize('n_samples', [99, 999])
def test_identical_systems_are_not_significant(name, metric_cls, test_type, n_samples, monkeypatch):
    monkeypatch.setenv('SACREBLEU_SEED', '12345')
    hypotheses = ['one two three four', 'five six seven eight']
    metric = metric_cls()
    _, results = PairedTest(
        [('baseline', hypotheses), ('identical', list(hypotheses))],
        {metric_cls.__name__: metric}, [hypotheses],
        test_type=test_type, n_samples=n_samples,
    )()
    baseline, identical = results[name]
    assert baseline.score == identical.score
    assert identical.p_value == 1.0


@pytest.mark.parametrize('name, metric_cls', [('BLEU', BLEU), ('chrF2', CHRF), ('TER', TER)])
@pytest.mark.parametrize('n_pairs', [1, 2])
def test_randomization_matches_exhaustive_label_swaps(name, metric_cls, n_pairs, monkeypatch):
    monkeypatch.setenv('SACREBLEU_SEED', '12345')
    baseline = ['one two three four'] * n_pairs
    candidate = ['five six seven eight'] * n_pairs
    references = [baseline]
    metric = metric_cls()

    def difference(left, right):
        return abs(metric.corpus_score(left, references).score -
                   metric.corpus_score(right, references).score)

    observed = difference(baseline, candidate)
    null = []
    for swaps in product([False, True], repeat=n_pairs):
        left = [b if swap else a for a, b, swap in zip(baseline, candidate, swaps)]
        right = [a if swap else b for a, b, swap in zip(baseline, candidate, swaps)]
        null.append(difference(left, right))
    exact_p = sum(value >= observed for value in null) / len(null)
    assert exact_p == 2 ** (1 - n_pairs)

    _, results = PairedTest(
        [('baseline', baseline), ('candidate', candidate)],
        {metric_cls.__name__: metric}, references,
        test_type='ar', n_samples=999,
    )()
    # The API samples swaps; the oracle enumerates every possible assignment.
    assert results[name][1].p_value == pytest.approx(exact_p, abs=0.05)


@pytest.mark.parametrize('stats, observed, expected', [
    ([0.0, 0.0, 0.0], 0.0, 1.0),
    ([0.0, 1.0, 1.0, 2.0], 1.0, 0.8),
    ([0.0, 1.0, 1.0, 2.0], 0.5, 0.8),
    ([0.0, 1.0, 2.0], 3.0, 0.25),
    ([1.0, 2.0, 3.0], 0.0, 1.0),
])
def test_p_value_includes_ties(stats, observed, expected):
    assert _compute_p_value(np.array(stats), observed) == expected
