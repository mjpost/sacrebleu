import pytest

from sacrebleu.metrics import BLEU, CHRF
from sacrebleu.significance import PairedTest


@pytest.mark.parametrize('metric_factory', [CHRF, lambda: BLEU(tokenize='none')])
@pytest.mark.parametrize(
    'test_type, n_samples, n_ar_confidence, expected_ar, expected_bs',
    [
        ('bs', 41, -1, None, 41),
        ('bs', 41, 0, None, 41),
        ('bs', 41, 7, None, 41),
        ('bs', 0, 7, None, 1000),
        ('ar', 41, -1, 41, None),
        ('ar', 41, 0, 41, 1000),
        ('ar', 41, 7, 41, 7),
    ],
)
def test_paired_test_signature_sample_counts(
    monkeypatch,
    metric_factory,
    test_type,
    n_samples,
    n_ar_confidence,
    expected_ar,
    expected_bs,
):
    monkeypatch.setenv('SACREBLEU_SEED', '12345')
    systems = [
        ('baseline', ['a b c d', 'a b c d', 'd e f g']),
        ('candidate', ['a b c d', 'b a c d', 'z y x w']),
    ]
    refs = [['a b c d', 'b a c d', 'd e f h']]

    signatures, _ = PairedTest(
        systems,
        {'metric': metric_factory()},
        refs,
        test_type=test_type,
        n_samples=n_samples,
        n_ar_confidence=n_ar_confidence,
        n_jobs=1,
    )()

    sig = next(iter(signatures.values()))
    assert sig.info.get('ar') == expected_ar
    assert sig.info.get('bs') == expected_bs

    formatted = str(sig)
    short_formatted = sig.format(short=True)
    if expected_bs is None:
        assert 'bs:' not in formatted
        assert 'bs:' not in short_formatted
    else:
        assert f'bs:{expected_bs}' in formatted
        assert f'bs:{expected_bs}' in short_formatted

    if expected_ar is None:
        assert 'ar:' not in formatted
        assert 'ar:' not in short_formatted
    else:
        assert f'ar:{expected_ar}' in formatted
        assert f'ar:{expected_ar}' in short_formatted
