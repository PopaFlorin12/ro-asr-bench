# ro-asr-bench

Which local speech recognition model should you use for Romanian, and is it worth combining two of them?

This benchmark runs five Whisper models through the same decoder on the Romanian FLEURS test set, on clean audio and with added noise or other voices. Everything runs locally; the numbers below come from an RTX 3060 (12 GB).

## Findings

Word error rate in %, lower is better:

| Model | Clean | Pink noise, 10 dB | Other voices, 10 dB | Other voices, 5 dB | Speed (clean) |
|---|---|---|---|---|---|
| large-v3 | **8.5** | **14.4** | **12.6** | **23.2** | 11× real time |
| BuzzASR Romanian fine-tune | 8.6 | 15.1 | 12.9 | 24.7 | 11× |
| large-v3-turbo | 9.7 | 17.0 | 13.7 | 26.1 | 27× |
| small | 29.1 | 45.2 | 39.8 | 64.2 | 30× |
| base | 55.6 | 77.1 | 76.7 | 109.2 | 50× |

- **Use `large-v3` for accuracy and `large-v3-turbo` for speed.** Turbo makes about 1 more error per 100 words on clean speech and is roughly 2.5 times faster.
- **`small` and `base` are not usable for Romanian subtitles.**
- **The Romanian fine-tune is no better overall.** It ties with large-v3 on clean speech, although FLEURS is part of its training data, and is measurably worse with loud background voices (+0.5 to +2.5 points). It does write diacritics more reliably: they account for 0.2 points of its errors, against 0.9 for large-v3.
- **Combining the two did not help.** Falling back to the fine-tune when large-v3 is unsure changes the error rate by less than the measurement can detect in all four conditions.

Full tables with confidence intervals and the most common errors are in [results/RESULTS.md](results/RESULTS.md).

## How it is measured

- **Same decoder for every model:** faster-whisper, beam size 5, temperature 0. The fine-tune is converted to CTranslate2 first.
- **Romanian-aware normalisation:** old cedilla letters (ş, ţ) equal the correct ones (ș, ț), hyphens split words (`s-a` = `s a`), and `10.000` equals `10000`. Numbers written as words are not converted, so `cinci` → `5` counts as an error.
- **Confidence intervals that respect the data:** several speakers read the same sentence, so the bootstrap resamples sentences, not recordings. Models are compared on paired differences.
- **No tuning on the test answers:** the fallback threshold for one half of the sentences is chosen on the other half.
- **Repeatable noise:** generated from a seed per recording, so every model hears the same audio.

## Limitations

- FLEURS is read speech from Wikipedia-style sentences. Spontaneous conversation, regional accents and Romanian mixed with English may rank the models differently.
- The noise is synthetic, and noisy conditions use every third recording (295 of 883).
- The fallback picks whole utterances. Merging word by word is not tested.

## Run it

```bash
uv venv --python 3.12
uv pip install -e ".[cuda,convert,dev]"
pytest

# convert the fine-tune once (about 3 GB)
ct2-transformers-converter --model BuzzASR/romanian --output_dir data/buzz-ct2 \
    --copy_files tokenizer.json preprocessor_config.json --quantization float16

ro-asr-bench run base small large-v3-turbo large-v3 buzz-ro=data/buzz-ct2
ro-asr-bench report
```

The first run downloads the FLEURS test split (about 0.5 GB). `report` needs no GPU: the transcripts are in `results/`, so the scores can be checked without running any model.

| File | What it does |
|---|---|
| `normalize.py` | makes reference and transcript comparable |
| `data.py` | loads FLEURS and adds noise |
| `engine.py` | runs a model |
| `metrics.py` | error rates, alignment, bootstrap |
| `scoring.py` | scores a run, two-model fallback |

## Credits

Built with [Claude Code](https://claude.com/claude-code). Reference texts in `results/` come from [FLEURS](https://huggingface.co/datasets/google/fleurs) (CC BY 4.0). Models: [Whisper](https://github.com/openai/whisper), [BuzzASR](https://huggingface.co/BuzzASR/romanian). Code is MIT licensed.
