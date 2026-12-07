"""The Romanian FLEURS test set, and the noisy versions derived from it."""
from __future__ import annotations

import io
import tarfile
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16_000
CONDITIONS = ("clean", "pink10", "babble10", "babble5")
_FILES = ("data/ro_ro/test.tsv", "data/ro_ro/audio/test.tar.gz")


@dataclass(frozen=True)
class Utterance:
    key: str
    sentence_id: str
    reference: str
    audio: np.ndarray


def load_fleurs(folder: Path) -> list[Utterance]:
    """Utterances in file order; downloads the ~0.5 GB test split on first use."""
    import soundfile as sf
    from huggingface_hub import hf_hub_download

    for name in _FILES:
        if not (folder / name).is_file():
            hf_hub_download("google/fleurs", name, repo_type="dataset", local_dir=folder)
    rows = [line.split("\t") for line in (folder / _FILES[0]).read_text(encoding="utf-8").splitlines() if line]
    audio: dict[str, np.ndarray] = {}
    with tarfile.open(folder / _FILES[1]) as archive:
        for member in archive:  # read in memory: nothing from the archive is written to disk
            handle = archive.extractfile(member) if member.name.endswith(".wav") else None
            if handle is not None:
                samples, rate = sf.read(io.BytesIO(handle.read()), dtype="float32")
                if rate != SAMPLE_RATE:
                    raise ValueError(f"{member.name}: expected {SAMPLE_RATE} Hz, got {rate}")
                audio[Path(member.name).name] = samples
    missing = [r[1] for r in rows if r[1] not in audio]
    if missing:
        raise ValueError(f"{len(missing)} recordings missing from the archive, e.g. {missing[0]}")
    return [Utterance(r[1], r[0], r[2], audio[r[1]]) for r in rows]


def mix(speech: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Add noise at the given signal-to-noise ratio, scaled down if it would clip."""
    speech_power, noise_power = np.mean(speech**2), np.mean(noise**2)
    if speech_power == 0 or noise_power == 0:
        return speech
    mixed = speech + noise * np.sqrt(speech_power / noise_power / 10 ** (snr_db / 10))
    return (mixed / max(1.0, float(np.abs(mixed).max()))).astype(np.float32)


def pink_noise(length: int, rng: np.random.Generator) -> np.ndarray:
    spectrum = np.fft.rfft(rng.standard_normal(length))
    return np.fft.irfft(spectrum / np.sqrt(np.maximum(np.arange(len(spectrum)), 1)), length)


def babble(target: Utterance, pool: list[Utterance], rng: np.random.Generator, voices: int = 3) -> np.ndarray:
    """Other people reading other sentences at the same time, equally loud."""
    others = [u for u in pool if u.sentence_id != target.sentence_id]
    total = np.zeros(len(target.audio))
    for i in rng.choice(len(others), voices, replace=False):
        voice = np.resize(others[i].audio, len(target.audio))
        total += voice / (np.sqrt(np.mean(voice**2)) + 1e-9)
    return total


def apply_condition(target: Utterance, pool: list[Utterance], condition: str) -> np.ndarray:
    """Deterministic per recording, so every model hears exactly the same audio."""
    if condition == "clean":
        return target.audio
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}; use one of {', '.join(CONDITIONS)}")
    kind, snr = condition.rstrip("0123456789"), float(condition.lstrip("abcdefghijklmnopqrstuvwxyz"))
    rng = np.random.default_rng(zlib.crc32(f"{kind}:{target.key}".encode()))
    noise = pink_noise(len(target.audio), rng) if kind == "pink" else babble(target, pool, rng)
    return mix(target.audio, noise, snr)
