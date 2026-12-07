import numpy as np
import pytest

from ro_asr_bench.data import Utterance, apply_condition, mix
from ro_asr_bench.metrics import align, bootstrap_ci, edit_distance
from ro_asr_bench.normalize import normalize, strip_diacritics
from ro_asr_bench.scoring import Run, cascade, score


def make_run(model, texts, confidence=None):
    rows = [
        {"key": str(i), "sentence_id": str(i), "reference": "unu doi", "text": t, "audio_s": 2.0, "time_s": 1.0,
         "confidence": confidence[i] if confidence else 0.0}
        for i, t in enumerate(texts)
    ]
    return Run(model, "clean", rows)


@pytest.mark.parametrize(("raw", "words"), [
    ("Şi ţara", ["și", "țara"]),  # cedilla and comma-below forms are the same letter
    ("S-a dus.", ["s", "a", "dus"]),
    ("10.000 de lei", ["10000", "de", "lei"]),
    ("10 000 de lei", ["10000", "de", "lei"]),
    ("3.5 km, 1990 2000", ["3", "5", "km", "1990", "2000"]),
    ("„Da!”", ["da"]),
])
def test_normalize(raw, words):
    assert normalize(raw) == words


def test_strip_diacritics():
    assert strip_diacritics(["șțăâî"]) == ["staai"]


def test_align_agrees_with_edit_distance():
    ref, hyp = ["a", "b", "c", "d"], ["a", "x", "c", "d", "e"]
    assert align(ref, hyp) == [("b", "x"), ("", "e")]
    assert edit_distance(ref, hyp) == 2
    assert edit_distance([], hyp) == 5


def test_bootstrap_contains_the_rate_and_is_wider_for_dependent_groups():
    errors, lengths = [0, 0, 5, 5] * 20, [10] * 80
    low, high = bootstrap_ci(errors, lengths, list(map(str, range(80))))
    assert low < 0.25 < high
    grouped = bootstrap_ci(errors, lengths, [str(i % 4) for i in range(80)])
    assert grouped[1] - grouped[0] > high - low


def test_paired_difference_is_zero_for_identical_runs():
    assert bootstrap_ci([1, 2], [5, 5], ["a", "b"], [1, 2]) == (0.0, 0.0)


def test_mix_reaches_the_requested_snr():
    rng = np.random.default_rng(0)
    speech, noise = rng.standard_normal(50_000) * 0.01, rng.standard_normal(50_000)
    added = mix(speech, noise, 5) - speech
    assert 10 * np.log10(np.mean(speech**2) / np.mean(added**2)) == pytest.approx(5, abs=0.1)


def test_noise_is_deterministic_and_never_uses_the_same_sentence():
    rng = np.random.default_rng(0)
    pool = [Utterance(str(i), str(i), "", rng.standard_normal(800).astype("float32") * 0.1) for i in range(5)]
    first = apply_condition(pool[0], pool, "babble10")
    assert np.array_equal(first, apply_condition(pool[0], pool, "babble10"))
    assert not np.array_equal(first, pool[0].audio)
    with pytest.raises(ValueError, match="unknown condition"):
        apply_condition(pool[0], pool, "loud")


def test_score_separates_diacritic_errors():
    run = Run("m", "clean", [{"key": "a", "sentence_id": "1", "reference": "și țara mea", "text": "si tara mea",
                              "confidence": 0, "audio_s": 4, "time_s": 2}])
    result = score(run)
    assert result["wer"] == pytest.approx(2 / 3)
    assert result["wer_no_diacritics"] == 0
    assert result["speed"] == 2


def test_score_rejects_runs_on_different_recordings():
    with pytest.raises(ValueError, match="same recordings"):
        score(make_run("a", ["unu doi"]), make_run("b", ["unu doi"] * 2))


def test_cascade_switches_only_unsure_utterances_and_counts_both_costs():
    wrong = [i % 2 == 0 for i in range(40)]
    first = make_run("a", ["x y" if w else "unu doi" for w in wrong], [-1.0 if w else -0.1 for w in wrong])
    second = make_run("b", ["unu doi" if w else "x y" for w in wrong])
    combined, share = cascade(first, second)
    assert score(combined)["wer"] == 0
    assert share == 0.5
    assert combined.rows[0]["time_s"] == 2.0
    assert combined.rows[1]["time_s"] == 1.0
