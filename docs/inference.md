# Inference and control guide

This guide explains how to get the speech you want out of Irodori-TTS v5: which inputs the
model takes, how to write tags and captions, and how to adjust how strongly each input acts.
The [README](../README.md#quick-start) shows how to install and run the model;
[parameters.md](parameters.md#inference-runtimekey-samplingrequest-and-inferpy-options)
lists every option and its default.

On CUDA, `--low-vram` keeps idle model and codec weights in system RAM and moves them
back for the phase that uses them. This is useful when other applications share the GPU.
The active weights and intermediate tensors still need to fit on the device.

By default, low-VRAM mode uses page-locked RAM when available to speed up CUDA transfers.
If system RAM is tight, use `--low-vram --no-pin-memory`, uncheck **Pin weights in low-VRAM
mode** in Gradio, or set `low_vram=True, pin_memory=False` in `RuntimeKey`. The runtime
still reuses the CPU weights between requests, but transfers can take longer.
Torchao quantized weights use their own CPU/CUDA transfers; they are not page-locked
or kept as reusable CPU copies. Other weights in a quantized model still use the
optimizations above.

The examples use `infer.py`. The Gradio web UI (`gradio_app.py`) and the Python API
(`SamplingRequest`) take the same inputs; a request field is named like its option
(`--voice-caption` is `voice_caption`).

## Contents

- [The inputs at a glance](#the-inputs-at-a-glance)
- [Two ways to choose the voice](#two-ways-to-choose-the-voice)
- [Continuation](#continuation)
- [Tags](#tags)
- [Captions](#captions)
- [Reference audio](#reference-audio)
- [Guidance: how strongly each input acts](#guidance-how-strongly-each-input-acts)
- [Length and speed](#length-and-speed)
  - [Long text](#long-text)
- [Half-precision inference](#half-precision-inference)
- [CUDA graphs](#cuda-graphs)
- [Optimized inference kernels](#optimized-inference-kernels)
  - [Tuning](#tuning)
- [Fast decoder](#fast-decoder)
- [MeanFlow model](#meanflow-model)
- [Words that v5 misreads](#words-that-v5-misreads)
- [When the result is not what you wanted](#when-the-result-is-not-what-you-wanted)

## The inputs at a glance

| Input | Option | What it controls |
| --- | --- | --- |
| Text | `--text` | What is spoken. May contain tags. |
| Tags | written inside the text | Delivery of a span or from a point on, and non-verbal sounds at a point. |
| Reference audio | `--ref-wav` | Who speaks: the voice is cloned from a recording. |
| Voice caption | `--voice-caption` | Who speaks: the voice is described in words. |
| Style caption | `--style-caption` | How the whole utterance is delivered. |
| Preceding audio and its transcript | `--continuation-wav`, `--original-text` | Continuation: the new speech follows existing speech. |

Text is the only required input. Everything else is optional and can be combined, with one
exception: a request takes its voice from one source, so reference audio and a Voice caption
cannot be given together.

The three kinds of control work at different ranges:

- A **Voice caption** or **reference audio** fixes the speaker for the whole utterance.
- A **Style caption** describes the delivery of the whole utterance.
- **Tags** act locally, at the place in the text where they are written.

They can be combined freely, and none of them is required. Tags do most of the work for
expressive speech; a Style caption adds an overall mood; a voice source (reference or Voice
caption) is given when a particular voice is wanted. Without one the model chooses a voice
that suits the text.

## Two ways to choose the voice

### Voice cloning: reference audio

```bash
uv run --no-sync python infer.py \
  --hf-checkpoint Aratako/Irodori-TTS-v5-Small \
  --text "[cheerful, animated]おはようございます！今日も一日、よろしくお願いします。" \
  --ref-wav path/to/reference.wav \
  --style-caption "明るく元気な話し方。テンポはやや速めで、はきはきと発音する。" \
  --output-wav outputs/clone.wav
```

The voice follows the recording. See [Reference audio](#reference-audio) for what makes a
good recording.

### Voice design: Voice caption

```bash
uv run --no-sync python infer.py \
  --hf-checkpoint Aratako/Irodori-TTS-v5-Small \
  --text "[calm, measured narration]その夜、町には静かに雪が降りはじめた。" \
  --voice-caption "温かみのある響きと、滑らかで澄んだ低めの音域を持つ大人の男性の声。" \
  --style-caption "落ち着いたナレーション。一定のペースで、明瞭に、淡々と語る。" \
  --output-wav outputs/design.wav
```

The voice is generated from the description. A caption does not identify one speaker:
another seed gives another voice that fits the same description. To keep one designed voice
across many utterances, generate it once, pick a result you like and use that audio as
reference audio from then on.

### Neither

With no reference, no Voice caption and no preceding audio (see
[Continuation](#continuation)) the voice is not constrained and differs from run to run. A
Style caption and tags still apply.

## Continuation

Continuation generates speech that follows existing speech: the same speaker, in the same
recording conditions, picking up the flow of what was said. Give the existing audio and its
transcript; `--text` is only the new part, and the output contains the new part only.

```bash
uv run --no-sync python infer.py \
  --hf-checkpoint Aratako/Irodori-TTS-v5-Small \
  --continuation-wav path/to/previous.wav \
  --original-text "[calm, reflective]あの日のことは、今でもよく覚えています。" \
  --text "[pause]駅のホームで、[soft inhalation]彼女は何も言わずに手を振っていました。" \
  --output-wav outputs/continuation.wav
```

- Write `--original-text` as accurately as you can, including the tags that describe how the
  existing audio sounds. The two texts are joined as they are, so end the first or begin the
  second with the punctuation you want between them.
- Continuation combines with every other input: add `--ref-wav` or a Voice caption, and a
  Style caption, as for any request. Without them the voice is carried over from the
  preceding audio alone.
- The existing audio and the new audio share one window of 60 seconds (released model). When both do not fit,
  only the most recent part of the existing audio is used. The new part can be at most 59
  seconds long.
- Long texts can be generated piece by piece this way, each piece continuing the previous
  one.

## Tags

Tags are annotations written inside the text. They are not read aloud. There are two kinds.
[tag_examples.md](tag_examples.md) has about 100 complete texts with tags, grouped by use, to
copy and adapt.

### Free-form tags

A free-form tag `[...]` is a pair of square brackets that holds a short description in plain English. You are not limited to
a fixed list: the model reads the words. Free-form tags are used in two ways.

**Delivery tags** describe how the following words are spoken: an emotion, a manner, a voice
quality, a register. Put one where the delivery starts or changes, most often at the
beginning of the utterance or of a sentence. It has no closing tag: the model has learned
that it colors what follows, usually up to the next delivery tag. To bound an effect to
exact words, use a scoped tag.

```text
[calm, matter-of-fact]手続きは以上です。[pause][gentle, reassuring]何かあれば、いつでも聞いてくださいね。
[hesitant, shy]あの……[soft inhale]これ、受け取ってもらえますか。
[stern, commanding]全員、持ち場に戻れ。[low, tense]時間がない。
```

**Event tags** describe a sound made at that point: a breath, a laugh, a sigh, a gasp, a
pause. Put one exactly where the sound should be, including in the middle of a sentence or
at the very end.

```text
[soft breathy chuckle]まったく、君にはかなわないな。
ええと、[brief pause]たしか三丁目の角を、[soft inhalation]右に曲がったところです。
[sharp gasp]うそ、もうこんな時間!?
今日は本当に疲れた……[long breathy sigh]
```

How to write them:

- **Write in English**, in lower case. Tags in other languages are not expected to work.
- **Keep them short.** One to three words per description is typical: `[teasing]`,
  `[sharp gasp]`, `[soft breathy sigh]`.
- **Combine descriptions with commas** inside one tag: `[shy, breathy, hesitant]`,
  `[serious, composed narrative tone]`. Two or three descriptions are common.
- **Modify an event** with ordinary adjectives: `soft`, `sharp`, `quick`, `long`, `shaky`,
  `breathy`, `trailing`. `[gasp]`, `[sharp gasp]`, `[shaky gasp]` and `[quick breathy gasp]`
  are four different sounds.
- **Put tags next to each other** when you need both kinds at one point: an event followed
  by the delivery of what comes next, `[soft exhale][weary, breathy]もう、いいよ。`
- Longer phrases work too (`[laughing through speech]`, `[breathy sigh and inhalation]`),
  but common, simple wording is more reliable than an elaborate sentence.

A sound that is spelled out in the text is spoken as text: `はぁ` or `ふふっ` is read as
written, while `[breathy sigh]` or `[soft breathy giggle]` produces the sound without words.
Both can be used, also together.

### Scoped tags

Seven fixed tags of the form `<name>...</name>` enclose a span of text and change how that span is spoken:

| Tag | Effect on the enclosed text | Typical span |
| --- | --- | --- |
| `<soft>` | Soft, gentle, quiet voice | A whole utterance or sentence |
| `<whisper>` | Whispered | A whole utterance or sentence, or a phrase |
| `<slow>` | Spoken slowly, drawn out | A whole utterance, or a word or phrase |
| `<fast>` | Spoken quickly | A clause or sentence |
| `<forceful>` | Forceful, loud, projected | A clause or sentence |
| `<emphasis>` | The word or phrase is emphasized | One word or a short phrase |
| `<stress>` | Strong stress on a word | One word |

```text
<soft>[gentle, breathy]おやすみなさい。また明日ね。</soft>
これは<emphasis>絶対に</emphasis>誰にも言わないでください。
[alarmed, urgent shouting]<forceful><fast>早く逃げて!</fast></forceful>
<whisper>ここだけの話なんだけど、</whisper>[playful, teasing]実はもう知ってたんだ。
[drawn-out, realizing]<slow>へえ、そうなんだ。</slow>[quick gasp]<fast>あ、いけない、もう行かなきゃ。</fast>
```

- A scoped tag may enclose the **whole text**. `<soft>`, `<whisper>` and `<slow>` are most
  often used this way; `<emphasis>` and `<stress>` are meant for a single word or short
  phrase within a sentence.
- Scoped tags **nest** (`<soft><slow>...</slow></soft>`, `<forceful>こっちが<emphasis>どれだけ</emphasis>…</forceful>`)
  and free-form tags can be written **inside** them.
- Close every tag you open. An opening tag without its closing tag applies to the rest of
  the text.
- `<slow>` and `<fast>` also change the predicted length of the enclosed text, so the
  automatic output length follows them.
- `<soft>` is by far the most common scoped tag in the training data and `<stress>` the
  rarest; expect `<stress>` to be the least reliable. `<emphasis>` covers most needs for
  highlighting a word.

Scoped tags say *which words*; free-form tags say *in what way*. They are often used
together: `<soft>[shy, breathy]…</soft>` marks the span as soft and describes its color.

### Why tags matter

In the training data, almost every expressive utterance carries tags, and text without any
tag is mostly plain reading. The model has learned this: **text without tags tends to come
out flat**, even when a Style caption asks for emotion. If you want expressive speech, write
at least one delivery tag at the start, and add event tags where a breath, a laugh or a
pause belongs. For neutral reading or narration, plain text or a narration tag such as
`[calm, measured narration]` is the right choice.

### Frequent tags

The model is not limited to a list, but descriptions it has seen often are the most
reliable. [tags.csv](tags.csv) lists the descriptions that occurred frequently in the
training data, in alphabetical order, each with a frequency tier: 1 for the most common
descriptions, 2 for common ones and 3 for less common ones.

Each row is one description, as written between commas inside a tag. The lower the tier
number, the more often the model has seen the wording, and the more reliably it can be
expected to work. The list is unselected and includes descriptions of sexual vocalizations.
The text box of the Gradio web UI suggests these descriptions while you type a tag, most
common first.

A few of the most common descriptions of each kind:

| Kind | Examples |
| --- | --- |
| Emotion and attitude | `calm`, `cheerful`, `flustered`, `gentle`, `playful`, `serious`, `shy`, `teasing` |
| Voice quality and manner | `breathy`, `breathless`, `hesitant`, `hushed`, `strained`, `trembling` |
| Narration | `calm narrative tone`, `measured narration`, `reflective narration` |
| Breaths | `audible breath`, `sharp inhale`, `soft breath`, `soft exhale`, `soft inhalation` |
| Gasps and sighs | `breathy sigh`, `gasp`, `sharp gasp`, `soft breathy sigh`, `soft sigh` |
| Pauses | `brief pause`, `long pause`, `pause`, `short pause` |
| Laughter | `breathy chuckle`, `laughing`, `soft breathy chuckle`, `soft breathy giggle` |

Breaths, gasps, sighs and pauses are the most frequent events and the most dependable.
Sounds such as coughing, yawning, throat clearing or tongue clicks can be written
(`[coughing]`, `[yawning]`, `[throat clear]`, `[mouth click]`) but were rare in training, so
results vary more; generate a few candidates.

## Captions

A caption is a free-form description in natural language. There are two, with separate
jobs:

- The **Voice caption** describes *who speaks*: the properties of the voice that stay the
  same whatever is said.
- The **Style caption** describes *how this utterance is spoken*: the performance.

Keep the two apart. Emotion and pace belong in the Style caption; age, gender, pitch and
timbre belong in the Voice caption. A Voice caption that says "angry" or a Style caption
that says "deep male voice" asks one input to do the other's job and works less well.

A Voice caption is worth writing when a particular voice is wanted, not by default: one
that does not fit the tags and the Style caption of the request tends to give noisy audio.

**Captions can be written in English or in Japanese.** Both languages were used in
training. Use whichever you describe sounds in more precisely.

Captions do not need to follow a template. Several ways of writing were used in training,
and all of them work:

| Pattern | Looks like |
| --- | --- |
| Descriptive sentence | A full sentence describing the voice or the performance. |
| Keyword list | Short terms separated by commas. |
| Note in parentheses | A terse note like a stage direction: `(…)` or `（…）`. |
| Instruction | A direction to the speaker: "Deliver this …", "Use a …", 「…でお願いします」. |
| Request | A casual request: "Can you make it sound …?", 「…な感じで話してほしいな」. |
| Listener's impression | What a listener hears: "You hear …", 「耳に届くのは…」. |

One or two sentences are enough. A caption has a token limit (256 for the released model);
a longer one is an error, not shortened.

### Voice caption

A Voice caption usually names, in this order of importance:

1. **Who**: gender and age impression (young woman, adult man, youthful, elderly).
2. **Pitch**: high, mid-high, mid, low-to-mid, low, deep.
3. **Resonance**: bright, light, airy, thin, warm, full, dark, nasal, chest or head
   resonance.
4. **Texture**: clear, smooth, soft, breathy, husky, raspy, gravelly, slightly strained.

Examples, one per pattern:

```text
A high-pitched, youthful feminine voice with a bright, clear resonance and a smooth texture.
A deep, low-pitched adult masculine voice with chest resonance and a slightly raspy texture.
young adult female, mid-high pitch, soft, airy resonance, smooth, lightly breathy texture
(adult man, low-to-mid register; warm, full resonance, smooth and clear)
Use a high-pitched young adult female voice. Keep the resonance light and airy, and make the texture soft and breathy.
You hear a young man's voice in a lower-mid register that sounds warm and focused; it comes across as smooth and clean.
```

```text
明るく澄んだ響きを持つ、高めの若い女性の声。濁りのない、なめらかでクリアな質感。
低めの音域を持つ成人男性の声。響きは重厚で温かみがあり、かすかな掠れが混じっている。
若い女性、中高音、柔らかくエアリーな響き、なめらかで息漏れのある声質
（成人男性、低音。深く胸に響く声、わずかなかすれ）
落ち着いた低めの大人の女性の声でお願いします。温かみのある響きで、なめらかな質感に。
耳に届くのは、明るく軽やかな響きを持った高音の若い女性の声。透明感があり、かすかに息が混じっている。
```

### Style caption

A Style caption usually covers some of the following; none is required:

- **Emotion and attitude**: calm, cheerful, flustered, tearful, teasing, serious.
- **Kind of speech**: narration, conversation, character performance, close and intimate
  talk.
- **Pace and rhythm**: slow, moderate, brisk; steady, bouncy, halting; where the pauses are.
- **Volume and energy**: hushed, soft, moderate, loud, projected.
- **Intonation**: flat, wide pitch movement, rising or falling at the end, trailing off.
- **Articulation and voice use**: crisp, relaxed, breathy, trembling, strained.
- **Course of the utterance**: how it begins, what happens in the middle, how it ends.

Examples:

```text
A calm, composed narrative performance delivered at a steady moderate pace with crisp articulation and natural phrasing.
An animated, cheerful, friendly conversational delivery with a bouncy rhythm and expressive pitch variation.
A slow, hushed, tender delivery with a brief pause after the first word, ending on a gentle, questioning rise.
panicked, urgent, tense, fast pace, loud, forceful projection, wide pitch swings, sharp breath between clauses
(matter-of-fact, calm; steady, even delivery at a moderate pace, clear articulation, falling finish)
Deliver this with bright, cheerful energy. Keep the pace lively and the rhythm bouncy, with clear articulation.
Can you make it sound really tired and resigned? Keep it slow and soft, and let it trail off with a sigh at the end.
```

```text
落ち着いた、淡々としたナレーション。中程度の速度と音量を保ち、明瞭に、一定のリズムで語る。
明るく親しみやすい、快活な話し方。弾むようなリズムで抑揚を豊かに使い、最後は丁寧に結ぶ。
控えめで内気な様子が伝わる、静かな語り口。ためらいがちなリズムで、最後は消え入るように音量を落とす。
遊び心、明るい、からかい調、普通の速さ、弾むようなリズム、明るい上昇調の結び、明瞭な発音
（明るく快活に。弾むような抑揚で、テンポよく。最後の単語は誇らしげに長く引き伸ばして）
自信たっぷりに、相手をからかうような芝居がかった口調で演じてください。言葉をはっきりと、大げさに。
すごく優しくて、どこか切ない雰囲気でお願い。ささやくような静かなトーンで、ゆっくり、間を大切にしながら話してほしいな。
```

A Style caption may mention events and their place ("a sharp gasp at the start", "trails
off into a breathy exhalation"). It works best when the text carries the matching tags:
the caption sets the overall performance, the tags fix where things happen.

## Reference audio

- **Length.** The model was trained with references between 1 second and 2 minutes long.
  A longer recording is cut to the length the checkpoint was trained with, 2 minutes for
  the released model (`--max-ref-seconds` changes the cap); a recording shorter than a
  second carries too little of the voice.
- **Content.** One speaker, clean speech, no music and little noise or reverberation. The
  model tends to reproduce the recording conditions together with the voice, so a noisy or
  distant reference can give noisy or distant speech.
- **Delivery carries over.** The reference also conveys a manner of speaking. A calm
  reference pulls the result towards calm speech even when tags and the Style caption ask
  for excitement. For expressive output, choose a reference whose delivery is close to what
  you want, or lower the reference guidance (see below).
- **Several clips.** `--ref-wavs a.wav b.wav` encodes each clip on its own and joins them.
  Use clips of the same speaker.
- **Loudness** is normalized before encoding (`--ref-normalize-db`, default −16), so a
  quiet or loud recording is fine. Normalization does not repair clipping or remove noise.
- **The transcript of the reference is not needed.** (The transcript is needed only for the
  preceding audio of a continuation.)

A Speaker Inversion embedding (`--ref-embed`) takes the place of reference audio for a
speaker it was trained on; see the [training guide](training.md).

## Guidance: how strongly each input acts

The RF model applies classifier-free guidance separately to each input. Each has its own
scale: a higher value makes the result follow that input more closely, a lower value gives
the model more freedom, and 0 switches that guidance off (the input is still given to the
model).

| Input | Option | Default |
| --- | --- | --- |
| Text (the words) | `--cfg-scale-text` | 3 |
| Reference audio | `--cfg-scale-speaker` | 5 |
| Voice caption | `--cfg-scale-voice` | 3 |
| Style caption | `--cfg-scale-style` | 5 |
| Tags | `--cfg-scale-tag` | 5 |

**The defaults are a reasonable starting point, not tuned optima.** They have not been
optimized per use case, and the best values depend on the voice, the text and what you are
after. If an input has too little or too much effect, changing its scale is the first thing
to try.

- **Tags or the Style caption are ignored**: raise `--cfg-scale-tag` or `--cfg-scale-style`
  (for example to 6 or 7). With reference audio, lowering `--cfg-scale-speaker` (for example
  to 3) also helps, because the reference pulls towards its own delivery.
- **The delivery is exaggerated, or the audio sounds harsh or distorted**: lower the scale
  of the input that is overdone. Very high scales cost naturalness and audio quality.
- **The voice does not resemble the reference**: raise `--cfg-scale-speaker`.
- **The voice does not fit the Voice caption**: raise `--cfg-scale-voice`.
- **Words are skipped, repeated or mispronounced**: raise `--cfg-scale-text` a little.

Change one scale at a time, in steps of about 1, and compare with a fixed `--seed`.

Each guidance acts during a part of the sampling process, given as a range of the flow time
`t` (1 is pure noise, 0 is the finished audio). Text and reference guidance act for
`t ≥ 0.5` (`--cfg-min-t`), Voice, Style and tag guidance for `t ≥ 0.7`
(`--cfg-min-t-voice`, `--cfg-min-t-style`, `--cfg-min-t-tag`). Lowering a value extends
that guidance further into sampling and strengthens its effect; this is a finer adjustment
than the scale and rarely needed.

`--cfg-guidance-mode alternating` takes the guided inputs in turn, one per step, instead of
guiding all of them at every step (tags are guided together with the text). Each step costs less, and each guidance acts on only some of the steps, so the result
differs from the default `independent`; scales found for one mode do not carry over to the
other.

RF defaults to 40 uniform Euler steps on every device. MeanFlow uses four steps.
For faster RF sampling, pass `--t-schedule-mode nonuniform` or choose **nonuniform**
in Gradio and leave the step count blank. This keeps the first 14 and last two
intervals of the original grid and combines the middle 24 into eight larger steps.
The voice and pronunciation can change. Passing only `--num-steps 24` gives 24
uniform steps.

## Length and speed

- By default the Duration Predictor sets the output length from the text, the tags, the
  voice and the Style caption. Pauses, events and `<slow>` / `<fast>` are counted.
- `--duration-scale` multiplies the predicted length: `1.1` to `1.2` for slower, more
  relaxed speech, `0.9` for faster speech. This is the simplest way to change the overall
  pace.
- `--seconds` sets the length directly. A length that is too short for the text makes the
  speech rushed or cuts words; one that is too long adds silence or stretched sounds.
- `--predict-seconds` prints the length that would be generated for the given inputs and
  exits without generating audio. It runs only the Duration Predictor, so it takes a
  fraction of a second once the model is loaded: use it to fit a text to a target length
  before generating. From Python, `InferenceRuntime.predict_seconds(request)` returns the
  same number for a single request.
- `InferenceRuntime.synthesize_batch` predicts durations together for requests without
  `seconds`. Batch composition can affect rounding, especially in BF16. A difference of
  one frame changes the duration by 40 ms and can also change the generated voice.
  Set `seconds` when you need a fixed duration.
- `--num-candidates N` generates several candidates. Use `--seed` to reproduce a result.

### Long text

Pass the whole text to `--text`, `SamplingRequest(text=...)` or Gradio with automatic
length. RF and MeanFlow keep the text together when it fits. If the transcript exceeds
the token limit or the scaled prediction exceeds the checkpoint window (60 seconds
for v5), the runtime returns one joined waveform per candidate.

The runtime prefers sentence boundaries outside quotes, then shorter phrases and
word boundaries. It targets 100 spoken characters per chunk, fewer for slower speech.
It keeps bracketed annotations and scoped tags together. A chunk that still exceeds
the window is split again. Shorten a tagged span that cannot fit on its own.
The limit is 512 chunks per request.

Chunks share the supplied voice reference and Style caption. Without a reference,
the first chunk establishes each candidate's voice, including a voice designed with
a Voice caption. The remaining chunks use that candidate's first audio latents as
their reference. Each chunk advances the seed by one. Tail trimming applies per
chunk when enabled. A 300 ms pause separates adjacent chunks. SilentCipher marks
the joined recording in blocks aligned to its message period to limit peak GPU memory.

`--predict-seconds` sums the chunk estimates and the pauses without generating audio.
It cannot account for the first chunk's generated voice or for tail trimming.

To keep the single-pass behavior, use `--no-split-long-text`,
`SamplingRequest(..., split_long_text=False)` or uncheck **Split long text automatically**.
Manual duration, an explicit `--max-seconds` and [continuation](#continuation) always
use one pass. Caption token limits still apply in both modes.

## Half-precision inference

Choose the model and codec precision independently in Gradio or with
`--model-precision` and `--codec-precision` in `infer.py` or `gradio_app.py`.
Both default to `fp32`. FP16 requires CUDA. BF16 works on CUDA and XPU.
Both formats use half the storage of FP32 for floating-point weights.

For example, to start Gradio with a BF16 model and an FP16 codec, run

```bash
uv run --no-sync python gradio_app.py --model-precision bf16 --codec-precision fp16
```

The runtime converts published FP32 checkpoints in memory and leaves the files
unchanged. To skip conversion on subsequent loads, you can
[export packed FP16 or BF16 files](packed_weights.md). Match each
precision setting to its file. You can mix packed and original files.
The [fast decoder](#fast-decoder) always runs in FP32, so its codec precision
setting applies only to the encoder.

### FP16 accumulation

FP16 matrix multiplication can use FP16 accumulation to speed up inference on
consumer GeForce GPUs, at the cost of a slightly different output.

Choose accumulation independently for the model and the full DACVAE decoder.
These options work with original and packed weights. They leave the weight
and output dtypes unchanged.

| Component | Default | How to change it |
| --- | --- | --- |
| FP16 model | Enabled for fused DiT attention and eligible projections | Use `--no-model-fp16-accum` for FP32 accumulation. |
| FP16 decoder | Disabled in noise-sensitive convolutions to reduce high-frequency artifacts | Use `--decoder-fp16-accum` to allow FP16 accumulation there. |

Pass these flags to `infer.py`, `gradio_app.py` or `profile_inference.py`.
In Gradio, open **Precision, codec and tokenizer options** and use the
**FP16 accumulation for model** and **FP16 accumulation for decoder**
checkboxes. The flags only apply when using FP16.


## MXFP8 inference

Blackwell RTX and RTX PRO GPUs support optimized MXFP8 inference, using the
weights from [Aratako/Irodori-TTS-v5-Small-MXFP8](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MXFP8)
for the model, the full codec or both. A few precision-sensitive operations
will use higher precision to compute. You can also [create these weights yourself](packed_weights.md#mxfp8).

Under this mode, `--attention-precision` controls the precision used for attention computation.
The default value gives a good balance of speed and accuracy on the device.


## CUDA graphs

CUDA graphs are enabled by default for FP16, BF16 and FP32 on NVIDIA Ampere or newer GPUs
with Triton. Low-VRAM mode and TorchAO quantization disable replay.
Recording a graph adds time to the first request for each input shape.
Keep the runtime alive to reuse graphs across requests.

Padding can change the predicted duration or voice even with the same seed. To disable
replay, pass `--no-rf-cuda-graph` for RF or `--no-mf-cuda-graph` for MeanFlow, or
uncheck **CUDA Graph replay** in Gradio.

Standard LoRA adapters reuse the same graphs as the base model for matching input
shapes. Switching adapters updates the weights in place and keeps a copy of the
affected base weights on the GPU. BF16 rounding can differ from unmerged inference.
Loading adapters with trained biases, DoRA or other unsupported targets disables
replay for the rest of the runtime, even after switching back to the base model.

## Optimized inference kernels

On supported NVIDIA GPUs, FP16 and BF16 sampling graphs prefer the
built-in fused kernels. They combine operations such as attention and its output
gate, reducing the number of times intermediate tensors pass through GPU memory.
Installing FlashAttention separately is optional. It can help other model
layouts and encoder paths that use standard attention.

The fused kernels need compiling before use, which can add several seconds to
the first request.

Datacenter Blackwell (SM100 and SM103) doesn't have fused kernels yet, and
prefers FlashAttention 4. If the external kernel is unavailable, the runtime
uses PyTorch attention. The audio encoders retain their standard attention path
on these devices.

### Triton

Triton provides the core CUDA graph kernels, including normalization, rotary
embeddings, gated attention and duration prediction. The full DACVAE codec
also uses Triton for upsampling and convolutions. On Linux, install the
`cu128` or `cu132` extra. On Windows x64, use `uv sync --extra cu132` to
include Triton. Without Triton, use the original codec weights and expect
inference to run without graph replay.

### CuTe DSL

CuTe DSL adds candidates for gated attention, query and key normalization
with rotary embeddings, fused SwiGLU and the codec's Snake activation.
On SM90 and newer GPUs it can also fuse the two convolutions in each
96-channel DACVAE residual block. Hopper also uses CuTe DSL for packed
sampling, decoder upsampling, dilated and pointwise convolutions and
the final mono output. On SM12x, FP16 model accumulation enables
additional projection GEMMs, fused QKVG and TMA-fed SwiGLU.
The runtime considers these kernels
automatically when the packages and tensor layout allow it.
To try them, run `uv pip install 'nvidia-cutlass-dsl[cu13]==4.9.0' apache-tvm-ffi`
after syncing `cu132`.

### FlashAttention

- **FlashAttention 2** comes with supported PyTorch CUDA builds. Half-precision
  sampling graphs can use it for variable-length inputs when fused and paged
  attention are unavailable.
- **FlashAttention 3** is included in both CUDA extras on Linux x86-64.
  On Ampere, Ada and Hopper, the runtime tests the installed kernel before
  using it. On Hopper, supported audio and text encoders prefer PyTorch's
  variable-length attention, with FlashAttention 3 as a fallback. On Windows
  x64, use PyTorch's built-in FlashAttention 2 with `cu132`.
- **FlashAttention 4** enables paged sampling and variable-length attention
  for supported Blackwell layouts. On Linux or Windows x64, run
  `uv pip install flash-attn-4==4.0.0b44` after syncing `cu128`, or
  `uv pip install 'flash-attn-4[cu13]==4.0.0b44'` for `cu132`.

Set `IRODORI_ATTENTION_BACKEND=sdpa` before starting the runtime to disable
external FlashAttention 3 and 4 kernels. The fused DiT kernels and PyTorch's
built-in attention remain available.

### Tuning

Set `IRODORI_AUTOTUNE` before starting inference. Benchmarking candidates
can slow down the first request for a new shape.

| Mode | How the runtime selects a kernel |
| --- | --- |
| `auto` (default) | Try the selected GPU profile, then cached measurements. Time the candidates if neither has a match. |
| `off` | Use a matching profile or the first eligible candidate. Skip the timing cache and benchmarks. |
| `on` | Skip profile choices for tunable kernels. Reuse cached measurements and benchmark missing shapes. |

Measurements persist in `~/.cache/irodori/tuning.sqlite3`. Point
`IRODORI_TUNING_CACHE` at a new file to repeat measurements with `on`.
Set `IRODORI_TUNING_DIR` to use a directory of JSON profiles in place of
the bundled directory. The loader warns and skips [outdated profiles](tuning.md#using-a-profile).
For a new GPU, the [quick and full sweeps](tuning.md#adding-a-gpu-profile)
generate rules for neighboring lengths without loading weights. Add
`--batch-size 1 4 8` to either sweep to pre-tune for those candidate counts
in one profile. Use `auto` or `off` when running with an exported profile.

**Deterministic model inference** is enabled by default. It excludes
atomic split-K reductions from fused DiT projections. To allow these
potentially faster kernels, clear the checkbox in Gradio or pass
`--no-model-deterministic`. Repeated runs with the same seed can then
produce different waveforms.

## Fast decoder

The codec turns the generated latents into a waveform. `--codec-repo` selects it, and
`Aratako/Semantic-DACVAE-Japanese-32dim-Fast-Decoder` is a codec with the same encoder as
the default one and a smaller decoder:

```bash
uv run --no-sync python infer.py --hf-checkpoint Aratako/Irodori-TTS-v5-Small \
  --codec-repo Aratako/Semantic-DACVAE-Japanese-32dim-Fast-Decoder \
  --text "[calm, matter-of-fact]明日の会議は、十時からに変更になりました。" \
  --output-wav outputs/sample_fast.wav
```

- **The output is 24 kHz**, not 48 kHz: it has no content above 12 kHz. `result.sample_rate`
  and the saved file carry the rate.
- **The decoder has 9.2M parameters** against 65M, and decodes several times faster; the
  difference is largest on a CPU. Sampling is unchanged, so the gain in total time depends
  on how much of it was decoding: it is largest with few sampling steps.
- **Everything before decoding is the same.** The latents are the same, reference audio
  and the preceding audio of a continuation are encoded as before (at 48 kHz, whatever the
  rate of the file), and lengths in seconds do not change. Latents saved with one codec
  can be decoded with the other.
- **Samples can exceed 1.0.** The decoder has no limiter, so a peak can pass full scale
  where the speech is loud. If the absolute peak exceeds 1.0, `save_wav` divides all channels
  by that peak to prevent clipping in 16-bit WAV files. Lower peaks and the waveform
  returned by the Python API are unchanged.
- `--codec-precision bf16` and `--codec-precision fp16` apply to the encoder only. The decoder runs in `fp32`.

On NVIDIA GPUs, `synthesize_batch` can decode requests of different lengths together
with the fast decoder. Graph replay packs clips into one sequence with gaps that
isolate neighbouring clips and resets the rotary positions for each clip. Each group
fits within one clip's frame budget including gaps or padding.
Continuations, requests with multiple candidates and low-VRAM mode keep per-request decoding.

## MeanFlow model

[Aratako/Irodori-TTS-v5-Small-MF](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF) is
a distilled model that generates in 4 steps by default. Use `--num-steps` to change
the number of steps. The following options apply to MeanFlow.

- **No voice design.** It does not accept a Voice caption. Choose the voice with reference
  audio (or leave it unconstrained).
- **No guidance settings.** Guidance was distilled into the weights, so the guidance
  options of the previous section and the RF sampler options have no effect. To change how strongly an input acts,
  change the input itself (the wording of tags and of the Style caption, the reference), or
  use the RF model.
- Style captions, tags, reference audio, continuation and the length options work as for
  the RF model.

```bash
uv run --no-sync python infer.py \
  --hf-checkpoint Aratako/Irodori-TTS-v5-Small-MF \
  --text "[cheerful, animated]おはようございます！今日も一日、よろしくお願いします。" \
  --ref-wav path/to/reference.wav \
  --style-caption "明るく元気な話し方。テンポはやや速めで、はきはきと発音する。" \
  --output-wav outputs/meanflow.wav
```

## Words that v5 misreads

The tokenizer keeps many long phrases and words as one token. v5 garbles some of those that
were rare in its training data, such as 源泉徴収票 or all-caps `GOOGLE`, although it reads them
correctly when split into shorter tokens or mapped to a better-trained letter-case token.
`irodori_tts/v5_token_splits.tsv` lists such words with their replacement tokens, and the
runtime can apply it to the spoken text (not to captions or tags). Words that are not listed
keep their tokens, and the input string is not rewritten.

This is off by default. To turn it on, use `--split-rare-tokens`,
`RuntimeKey(..., split_rare_tokens=True)` or check **Split misread words**, which takes effect
without loading the model again.

To add a word, add a line to `irodori_tts/v5_token_splits.tsv`. The first command shows how
words are tokenized, with candidate lines for those that are not listed; the second checks the
whole file against the `sbintuitions/modernbert-ja-310m` vocabulary. A listed word cannot be part
of another word's replacement, so the first command also names the lines that already use the word;
change those lines together with the new one:

```bash
uv run --no-sync python -m irodori_tts.token_split 源泉徴収票 HashMap GOOGLE
uv run --no-sync python -m irodori_tts.token_split
```

## When the result is not what you wanted

| Symptom | Try |
| --- | --- |
| Flat, read-aloud delivery | Add a delivery tag at the start and event tags where they belong; add a Style caption; raise `--cfg-scale-tag` / `--cfg-scale-style`. |
| A tag has no audible effect | Use a more common wording (see [frequent tags](#frequent-tags) and [tags.csv](tags.csv)); move an event tag to the exact position; raise `--cfg-scale-tag`; try other seeds. |
| A scoped tag is read aloud or ignored | Check the spelling: only the seven tags of the [table](#scoped-tags) exist, each with its closing tag. |
| The Style caption has little effect with reference audio | Lower `--cfg-scale-speaker`; raise `--cfg-scale-style`; use a reference with a closer delivery; add tags. |
| The voice changes between utterances with a Voice caption | Expected: fix a generated voice by using its audio as reference audio. |
| Speech too fast or too slow | `--duration-scale`, or `<slow>` / `<fast>` on the span concerned. |
| Words dropped or garbled | Raise `--cfg-scale-text`; shorten the text; write unusual words in kana; generate several candidates. |
| Harsh or distorted audio | Lower the guidance scales you raised; check the quality of the reference. |
| Noise or room sound in the output | Use a cleaner reference. |

Generation is random: for anything that matters, generate a few candidates
(`--num-candidates`) and choose.
