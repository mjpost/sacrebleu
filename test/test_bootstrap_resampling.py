import tracemalloc

import numpy as np
import pytest

from sacrebleu.metrics import BLEU, CHRF, TER
from sacrebleu.significance import (
    PairedTest,
    Result,
    _bootstrap_resample,
    _paired_ar_test,
    estimate_ci,
)


@pytest.mark.parametrize('metric', [BLEU(tokenize='none'), CHRF(word_order=2), TER()])
def test_seeded_bootstrap_matches_full_gather(metric, monkeypatch):
    monkeypatch.setenv('SACREBLEU_SEED', '42')
    refs = [['a b c d', 'one two three four', 'a a b c', 'x']]
    hyps = ['a b c d', 'three four', 'a a a', 'x y']
    stats = metric._extract_corpus_statistics(hyps, refs)
    indices = np.random.default_rng(42).choice(len(stats), size=(31, len(stats)))
    samples = np.array(stats, dtype='float32')[indices]
    expected = [metric._compute_score_from_stats(s.sum(0)).score for s in samples]

    seed, scores = _bootstrap_resample(stats, metric, n_samples=31)
    assert seed == '42'
    assert [score.score for score in scores] == expected


@pytest.mark.parametrize('test_type', ['bs', 'ar'])
def test_paired_confidence_matches_seeded_draws(test_type, monkeypatch):
    monkeypatch.setenv('SACREBLEU_SEED', '42')
    refs = [['a b c d', 'one two three four', 'a a b c', 'x']]
    hyps = ['a b c d', 'three four', 'a a a', 'x y']
    metric = CHRF()
    _, scores = PairedTest(
        [('base', refs[0]), ('system', hyps)], {'chrF': metric}, refs,
        test_type=test_type, n_samples=31, n_ar_confidence=31, n_jobs=1)()

    rng = np.random.default_rng(42)
    if test_type == 'ar':
        # The shuffle masks are drawn before the confidence resamples.
        rng.integers(2, size=(31, len(hyps)), dtype=bool)
    stats = metric._extract_corpus_statistics(hyps, refs)
    indices = rng.choice(len(stats), size=(31, len(stats)))
    samples = np.array(stats, dtype='float32')[indices]
    expected = [metric._compute_score_from_stats(s.sum(0)).score for s in samples]
    result = scores[metric._aggregate_and_compute(stats).name][1]
    assert isinstance(result, Result)
    assert (result.mean, result.ci) == estimate_ci(np.array(expected))


def test_bootstrap_avoids_materializing_all_resampled_statistics():
    if tracemalloc.is_tracing():
        pytest.skip('Cannot isolate allocations in an existing trace')

    metric = CHRF(word_order=2)
    stats = [[12, 10, 8] * metric.order] * 512
    n_samples = 128
    full_gather_bytes = n_samples * len(stats) * len(stats[0]) * 4
    tracemalloc.start()
    try:
        _bootstrap_resample(stats, metric, n_samples=n_samples)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak < full_gather_bytes // 2


def test_randomization_does_not_cast_the_entire_mask_to_integers():
    if tracemalloc.is_tracing():
        pytest.skip('Cannot isolate allocations in an existing trace')

    # The full mask is boolean, but multiplication with integer statistics
    # also allocates a temporary integer array if all trials are done at once.
    metric = BLEU(tokenize='none')
    refs = [['a b c d'] * 512]
    hyps = ['a b c d'] * 511 + ['a b c x']
    stats = metric._extract_corpus_statistics(refs[0], refs)
    baseline = {'BLEU': (np.asarray(stats), Result(metric._aggregate_and_compute(stats).score))}
    n_trials = 2049
    tracemalloc.start()
    try:
        _, results = _paired_ar_test(
            baseline, 'system', hyps, refs, {'BLEU': metric}, n_samples=n_trials, seed=42)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert results['BLEU'].score < baseline['BLEU'][1].score
    assert peak < n_trials * len(hyps) * np.dtype(int).itemsize
