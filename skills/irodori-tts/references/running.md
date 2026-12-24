# Running Irodori-TTS and adjusting the result

Two ways to run it: the command line of the repository, or the OpenAI-compatible server.
Both take the same inputs.

## Command line (`infer.py`)

Which one: if the user has a server running (`curl -s http://localhost:8088/health`
answers, or they gave a URL), use it; otherwise use the command line in a clone of the
repository. If neither is set up, ask the user before installing anything: the model needs
several GB of downloads and, in practice, a GPU.

Repository: https://github.com/Aratako/Irodori-TTS (Python 3.12+, `uv`). Install once with
`uv sync --extra cu128` (NVIDIA; or `cpu`, `rocm`, `xpu`), then run from the repository
root. `Aratako/Irodori-TTS-v5-Small` is the released model. File paths are relative to the
directory the command runs in; the output directory is created if missing.

```bash
# Designed voice
uv run --no-sync python infer.py \
  --hf-checkpoint Aratako/Irodori-TTS-v5-Small \
  --text '[calm, measured narration]その夜、町には静かに雪が降りはじめた。' \
  --voice-caption '温かみのある響きと、滑らかで澄んだ低めの音域を持つ大人の男性の声。' \
  --style-caption '落ち着いたナレーション。一定のペースで、明瞭に、淡々と語る。' \
  --output-wav outputs/design.wav

# Cloned voice
uv run --no-sync python infer.py \
  --hf-checkpoint Aratako/Irodori-TTS-v5-Small \
  --text '[cheerful and animated]おはようございます!今日も一日、よろしくお願いします。' \
  --ref-wav path/to/reference.wav \
  --style-caption '明るく元気な話し方。テンポはやや速めで、はきはきと発音する。' \
  --output-wav outputs/clone.wav

# Continuation of existing audio
uv run --no-sync python infer.py \
  --hf-checkpoint Aratako/Irodori-TTS-v5-Small \
  --continuation-wav path/to/previous.wav \
  --original-text '[calm, reflective]あの日のことは、今でもよく覚えています。' \
  --text '駅のホームで、[soft inhalation]彼女は何も言わずに手を振っていました。' \
  --output-wav outputs/continuation.wav
```

Put the text and the captions in single quotes: they contain `!`, `<`, `>`, `[`, `]`.

Useful options:

- `--num-candidates N`: several results in one run. With `--output-wav outputs/a.wav` the
  files are `outputs/a_001.wav`, `outputs/a_002.wav`, ...; `outputs/a.wav` itself is not
  written. With one candidate the file is `outputs/a.wav`.
- `--seed N`: reproducible result. Without it a random seed is drawn and printed as
  `[seed] used_seed: N`; candidate number i (from 0) uses seed `N + 100000 * i`.
- `--ref-wavs a.wav b.wav`: several reference clips of one speaker.
- `--duration-scale 1.1` (slower) or `0.9` (faster): the simplest way to change the pace.
- `--predict-seconds`: prints `Predicted: 12.34 s`, the length that would be generated for
  these inputs, and exits without generating (no file is written). Only the Duration
  Predictor runs, so apart from loading the model it is instant. Use it whenever a length
  was asked for; it takes the same inputs as a generation (text, captions, reference,
  continuation, `--duration-scale`).
- `--seconds S`: forces the length; see the caution in SKILL.md.
- `uv run --no-sync python infer.py --help` lists everything.

One run of `infer.py` generates one text and loads the model each time, which takes far
longer than the generation. For more than about five lines, load it once in a script.
Save the script in the repository root and run it from there
(`uv run --no-sync python script.py`); from another directory `import irodori_tts` fails
unless `PYTHONPATH` is set to the repository root:

```python
from irodori_tts.inference_runtime import (
    InferenceRuntime,
    RuntimeKey,
    SamplingRequest,
    download_hf_checkpoint,
    save_wav,
)

checkpoint = download_hf_checkpoint("Aratako/Irodori-TTS-v5-Small")
runtime = InferenceRuntime.from_key(
    RuntimeKey(checkpoint=str(checkpoint), model_device="cuda", codec_device="cuda")
)
lines = {
    "greeting": "[cheerful and energetic]おはよう!今日もいい天気だね!",
    "angry": "[furious, shouting]<forceful>いいかげんにしろよ!</forceful>",
}
for name, text in lines.items():
    result = runtime.synthesize(
        SamplingRequest(text=text, ref_wav="outputs/voice_001.wav", num_candidates=3),
        log_fn=None,
    )
    for i, audio in enumerate(result.audios, start=1):
        save_wav(f"outputs/{name}_{i:03d}.wav", audio, result.sample_rate)
    print(name, "seed", result.used_seed)
```

`runtime.predict_seconds(SamplingRequest(text=text, ...))` returns the length in seconds
without generating; with the model loaded, checking and adjusting many texts takes
moments. The server has an endpoint for the same purpose (below).

The fields of `SamplingRequest` are named like the options (`--voice-caption` is
`voice_caption`, `--cfg-scale-speaker` is `cfg_scale_speaker`).

Length of an existing file:

```bash
python3 -c "import wave,sys; w=wave.open(sys.argv[1]); print(w.getnframes()/w.getframerate())" outputs/a.wav
```

## MeanFlow model

`Aratako/Irodori-TTS-v5-Small-MF` is a distilled version of the model that generates in 4
steps instead of 40, so it is faster. Use it when speed matters (many lines,
interactive use); use the standard model when a Voice caption or guidance tuning is needed.
It is run the same way, with a different checkpoint:

```bash
uv run --no-sync python infer.py \
  --hf-checkpoint Aratako/Irodori-TTS-v5-Small-MF \
  --text '[cheerful and animated]おはようございます!今日も一日、よろしくお願いします。' \
  --ref-wav path/to/reference.wav \
  --style-caption '明るく元気な話し方。テンポはやや速めで、はきはきと発音する。' \
  --output-wav outputs/meanflow.wav
```

- **No Voice caption.** The voice comes from reference audio, or is left to the model. To
  get a described voice, generate a fixing line with the standard model and use it as
  reference audio here.
- **No guidance scales.** Guidance is distilled into the weights; the `--cfg-scale-*`
  options have no effect. To change how strongly an input acts, change the input (tag
  wording, Style caption, reference) or use the standard model.
- Tags, the Style caption, reference audio, continuation, `--predict-seconds` and the
  length options work the same. Everything this skill says about writing text applies.
- `--num-steps` changes the number of steps (default 4).

## Server (OpenAI-compatible)

Repository: https://github.com/Aratako/Irodori-TTS-Server. The standard fields are those of
the OpenAI speech API; everything specific to Irodori goes into the `irodori` object.

```bash
curl http://localhost:8088/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "irodori-tts",
    "input": "<soft>[gentle, breathy]おやすみなさい。[soft inhalation]また明日ね。</soft>",
    "voice": "none",
    "response_format": "wav",
    "irodori": {
      "voice_caption": "落ち着いた低めの女性の声。",
      "style_caption": "丁寧で穏やかな話し方。"
    }
  }' \
  --output speech.wav
```

- `voice`: the id of a reference voice registered on the server (a file in its `voices/`
  directory), or `"none"` for no reference. With a Voice caption use `"none"`.
- `irodori.ref_wav` / `irodori.ref_wavs`: reference files by path, as seen by the server.
- `irodori.original_text` + `irodori.continuation_wav`: continuation.
- `irodori.seed`, `irodori.cfg_scale_text`, `cfg_scale_speaker`, `cfg_scale_voice`,
  `cfg_scale_style`, `cfg_scale_tag`: as on the command line.
- `speed`: the OpenAI field, higher is faster.
- Long text is split into chunks automatically at punctuation, without breaking tags. Each
  chunk is generated on its own: a delivery tag at the start does not carry over to later
  chunks, so repeat the delivery tag every few sentences in long texts, and use a reference
  voice so the speaker stays the same.

With the OpenAI SDK, pass the object as `extra_body={"irodori": {...}}`.

Length without generating: send the same body to `POST /v1/audio/speech/duration`. The
answer is `{"seconds": 12.34, "chunks": [{"text": "...", "seconds": 12.34}]}`: the total,
and one prediction for each chunk the text is split into. Use it as `--predict-seconds` is
used on the command line.

```bash
curl http://localhost:8088/v1/audio/speech/duration \
  -H "Content-Type: application/json" \
  -d '{"model": "irodori-tts", "input": "[calm, measured narration]本日は、ご来店ありがとうございます。", "voice": "none"}'
```

## Guidance: how strongly each input acts

| Input | Option | Default |
| --- | --- | --- |
| Text (the words) | `--cfg-scale-text` | 3 |
| Reference audio | `--cfg-scale-speaker` | 5 |
| Voice caption | `--cfg-scale-voice` | 3 |
| Style caption | `--cfg-scale-style` | 5 |
| Tags | `--cfg-scale-tag` | 5 |

Every scale is a trade-off. Higher follows the input more closely and costs naturalness
and audio quality; lower sounds more natural and follows the input less. The inputs also
compete: a strong reference scale holds the voice and the manner of the recording and
leaves tags and Style caption less room, and raising one scale weakens the relative pull of
the others. When tuning by ear, change one scale at a time, in steps of about 1, with a fixed seed.
The one preset worth trying without listening is `--cfg-scale-speaker 3` for an expressive
line with a calm reference (`voice.md`). Fix the inputs first:
a better tag wording or a better reference helps more than a scale.

## When the result is not what was wanted

| Symptom | Try, in this order |
| --- | --- |
| Flat, read-aloud delivery | Add a delivery tag at the start and event tags where they belong; add a Style caption; raise `--cfg-scale-tag` / `--cfg-scale-style` to 6 or 7. |
| A tag has no audible effect | Use a more common wording (`tags.md`); move an event tag to the exact position; try other seeds; raise `--cfg-scale-tag`. |
| A scoped tag is read aloud or ignored | Check spelling and the closing tag; only seven scoped tags exist. |
| Tags and Style caption are ignored with reference audio | The reference pulls towards its own manner: use a reference with a closer delivery, or lower `--cfg-scale-speaker` to 3 and raise the tag and style scales. |
| The voice differs between lines with a Voice caption | Expected. Fix one generated result as reference audio. |
| Too fast or too slow | `--duration-scale`, or `<slow>` / `<fast>` on the span. |
| Words dropped, repeated or misread | Raise `--cfg-scale-text` a little; shorten the text; write unusual words in kana; generate several candidates. |
| Harsh or distorted audio | Lower the scales that were raised; check the reference. |
| Noise or room sound | Use a cleaner reference. |
| Error: text or caption too long | Nothing is truncated silently. Shorten the caption, or split the text. |

## What to report to the user

You normally cannot hear the output. Say which files were written, with which text, voice
source, captions and seed, and that the audio was not listened to. Offer candidates rather
than claiming a line sounds right.
