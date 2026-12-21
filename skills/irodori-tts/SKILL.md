---
name: irodori-tts
description: Write inputs for Irodori-TTS v5 (Japanese text-to-speech) and run it. Use when asked to generate speech, voice lines, narration, dialogue or audio samples with Irodori-TTS, or to write or fix its text tags, Voice/Style captions or reference-audio setup. Covers how to tag text so that it does not come out flat, how to describe a voice, and how to call infer.py or the OpenAI-compatible server.
---

# Irodori-TTS v5

Irodori-TTS v5 turns Japanese text into speech. The words alone are not enough: **how the
text is annotated decides whether the result sounds acted or read aloud.** Most of the work
of a good request is writing the inputs, and this skill is about that.

The model follows the tagging it was trained with. The rules and word lists of this skill
describe that tagging, so the goal is always text written the same way: the same wordings,
the same places, a similar number of tags.

## The inputs

| Input | Controls | Notes |
| --- | --- | --- |
| Text | What is spoken | Required. Japanese. Long text can span multiple 60-second passes. |
| Tags, written inside the text | Delivery from a point on, sounds at a point | Written in English. See below. |
| Reference audio | Who speaks (cloned from a recording) | One voice source per request: |
| Voice caption | Who speaks (described in words) | reference audio **or** Voice caption, never both. |
| Style caption | How the whole utterance is delivered | Optional, works with either voice source. |
| Preceding audio + its transcript | Continuation of existing speech | Optional. |

A voice source is optional, and leaving it out is the normal choice when the user has not
described a voice. The model then chooses a voice that suits the text; it changes from run
to run.

## Workflow

1. **Decide the voice** from what the user said about it.
   - A recording of the speaker is given: use it as reference audio. Reference audio is
     how a voice is fixed.
   - The user states anything about the voice, even only "a woman" or "an old man": write
     a Voice caption that says exactly that and no more. The text alone does not settle
     it; a line meant for a woman can come out in a man's voice.
   - The user says nothing about the voice ("a horror reading"): give no voice source. The
     model picks a voice that suits the text and tags. Do not invent a gender, an age or a
     timbre nobody asked for.
   - The same voice is needed more than once and there is no recording: generate one line
     and use that output as reference audio from then on. A Voice caption alone gives a
     different voice every time.
   - Several speakers (a dialogue): one request is one speaker. Generate each line on its
     own, with the reference audio of its speaker.

   Details: `references/voice.md`.
2. **Write the Style caption** when the request describes an overall manner that tags do
   not already cover; it is optional. One or two sentences on the overall performance.
   Voice caption = who (age, gender, pitch, timbre); Style caption = how (emotion, pace,
   energy). Do not mix them. Details: `references/captions.md`.
3. **Tag the text.** This is the step that matters most; follow the rules below and
   `references/tags.md`.
4. **Run** with `infer.py` or the server: `references/running.md`.
5. **Check and adjust.** You usually cannot listen to the result, so check what you can:
   the predicted length before generating when a length was asked for (see "Length"
   below), and that the files exist afterwards. Tell the user what you could not verify.
   Generation is random: for anything that matters, generate 2 to 4 candidates and let the
   user choose. Fixes for typical problems are in `references/running.md`.

## Tagging rules

Tags are not spoken. Expressive speech needs them: untagged text comes out as plain
reading, even with an emotional Style caption. (Plain reading is sometimes what is wanted:
neutral narration and casual talk are often untagged or carry a single tag.)

**Free-form tags `[...]`** hold a short English description, lower case.

- **Delivery tags** say how the following words are spoken. Use two or three descriptors
  separated by commas: `[calm, measured narration]`, `[shy, breathy]`,
  `[playful, teasing]` (two words joined by "and", as in `[cheerful and animated]`, are
  just as common). Put one at the start of the text; most texts have exactly one. Add
  another only where the delivery changes. A bare `[angry]` or `[sad]` is weaker than
  `[furious, shouting]` or `[tearful, trembling]`.
- **Event tags** produce a sound at that point: `[soft inhalation]`, `[pause]`,
  `[sharp gasp]`, `[breathy sigh]`, `[soft breathy giggle]`. Put them at the start, at the
  end, or after `、` `…` `。`, not inside a word. Adjectives choose the kind of sound
  (`soft`, `sharp`, `quick`, `long`, `shaky`, `breathy`): `[gasp]`, `[sharp gasp]` and
  `[shaky gasp]` are different sounds. Use the wordings of `references/tags.md` rather
  than inventing nouns such as `[laugh]` or `[cry]`.

**Scoped tags** enclose the words they affect and always need a closing tag. Only these
seven exist: `<soft>`, `<whisper>`, `<slow>`, `<fast>`, `<forceful>`, `<emphasis>`,
`<stress>`. `<soft>` and `<whisper>` usually wrap the whole text; `<emphasis>` one word or
short phrase; `<slow>`, `<fast>`, `<forceful>` a phrase or sentence. `<whisper>` is
whispering; `<soft>` is a soft, quiet voice and not a whisper. When the request asks for
whispering (囁く, ささやき, ひそひそ), use `<whisper>`, not `<soft>`. A delivery tag has no
end of its own: it stays in effect after a scoped tag closes, until the next delivery tag.

Order at the start of a text, as in the training data:

- `<soft>` / `<whisper>` around everything: the delivery tag goes inside, a leading sound
  outside: `<soft>[gentle, breathy]…</soft>`, `[soft breathy exhale]<soft>[teasing, breathy]…</soft>`.
- `<forceful>` / `<fast>` / `<slow>`: the delivery tag goes before them:
  `[furious, shouting]<forceful>ふざけるな!</forceful>`.

The shapes that cover most cases:

```text
[delivery]文。[sound]文。
<soft>[delivery]文。[sound]文。</soft>
[sound][delivery]文。
[sound]<soft>[delivery]文。[sound]文。</soft>
[delivery A]文。[sound][delivery B]文。
[delivery]文の<emphasis>一語</emphasis>を強調。
```

```text
[gentle, reassuring]大丈夫だよ。[soft inhalation]ゆっくりでいいから、話してみて。
<soft>[tender, breathy]おかえりなさい。[soft breathy sigh]今日も一日、お疲れさま。</soft>
[soft breathy giggle][playful, teasing]もう、また寝坊したの?
[calm, composed]大丈夫、落ち着いて。[sharp gasp][startled, breathy]……待って、今の音、なに?
[cheerful and enthusiastic]見て見て、<emphasis>ついに</emphasis>完成したんだよ!
```

How many free-form tags (scoped tags come on top). The right amount depends on how the
line is delivered and on its length: short texts take more tags per second than long ones.
A guideline, in free-form tags per ten seconds:

| Delivery | up to 8 s | 8 to 15 s | 15 to 30 s | 30 s and more |
| --- | --- | --- | --- | --- |
| Plain reading and talk (narration, announcements, conversation) | 0 to 4 | 1 to 2.5 | 0.5 to 1.7 | 0.3 to 1.4 |
| Acted lines (characters, emotional speech) | 3 to 6.5 | 2 to 5 | 1.5 to 4.5 | |
| Breath-heavy lines (whispered, close, intimate) | 4 to 7 | 2.5 to 5 | 2 to 4 | |

A reading with emotional movement (a horror story, a dramatic scene) and live commentary
count as acted lines. Read as a count: a 5-second acted line has two or three tags, a
20-second narration two, a 20-second whispered line about six. Of these, delivery tags are
one per text on average and rarely more than two; the rest are sounds. More tags than this
is not better: the model does not follow narration with five tags a sentence. Adult scenes
take more still (`references/adult.md`).

Fewer is not better either, and the rows differ a lot. Only plain reading and talk are
sparse. Acted and breath-heavy lines carry several times as many tags, most of them
breaths and other sounds between the phrases; do not thin them out to the figures of plain
reading. Count the tags of a finished text against the row of its own delivery and length.

A change of delivery that the request asks for (a gradual change, a character speaking
inside a narration) gets its delivery tag even where that exceeds the figure.

Do not:

- write tags in Japanese (`[笑い]`, `[怒って]`) or as stage directions (`(laughs)`, `*sigh*`);
- invent scoped tags (`<angry>`, `<happy>`, `<laugh>`); use a delivery tag instead;
- use SSML, emoji or markup of other TTS systems;
- describe the voice in a tag (`[young woman]`); that belongs in the Voice caption;
- put a long sentence in a tag; common short wordings are the most reliable.

Wordings the model knows well work best. `references/tags.md` lists dependable ones by
situation; the full frequency list is `docs/tags.csv` of the repository
(https://github.com/Aratako/Irodori-TTS/blob/main/docs/tags.csv, tier 1 = most frequent).

## Length

Let the model choose the length; it predicts it from the text, the tags and the captions.
When the user asks for "about N seconds", measure instead of estimating:

1. Write a draft.
2. Ask the model how long it would be, without generating:
   `infer.py ... --predict-seconds` prints `Predicted: 12.34 s` (or
   `runtime.predict_seconds(request)` from Python, or `POST /v1/audio/speech/duration` on
   the server, see `references/running.md`). For long text, this estimate includes the
   pauses between segments.
3. If it is more than about 10 % off, lengthen or shorten the spoken text (a sentence, a
   clause) and predict again. Removing tags is not a way to shorten: a tag's share of the
   time is not fixed. `--duration-scale` (0.9 to 1.1) is for small corrections only; it
   changes the speaking rate.
4. Generate.

Force a length (`--seconds`) only when the user needs an exact duration: too short rushes
or cuts words, too long adds silence. Manual duration is limited to 60 seconds.

## Guidance scales

Each input has a guidance scale that sets how strongly the model follows it:
`--cfg-scale-text` (default 3), `--cfg-scale-speaker` for reference audio (5),
`--cfg-scale-voice` for the Voice caption (3), `--cfg-scale-style` (5) and
`--cfg-scale-tag` (5). The MeanFlow model does not support them: it is distilled with the
guidance built into its weights, so the scales cannot be adjusted and the options have no
effect.

Every scale is a trade-off, in two ways:

- **Following the input against naturalness.** A higher scale follows its input more
  closely, and costs naturalness and audio quality: pushed far, the speech turns harsh,
  distorted or exaggerated. A lower scale sounds more natural and follows the input less.
- **One input against another.** The inputs pull on the same speech. Strong guidance on the
  reference audio keeps the voice close and also keeps the manner of the recording, which
  leaves the tags and the Style caption less room. Lowering it gives them more room and
  loosens the likeness of the voice. Raising the tag or style scale buys expression at the
  cost of stability.

So no setting is best for everything, and the defaults are the balance to start from.
Change a scale only for a reason (a symptom the user reports, or the one known case of an
expressive line with a calm reference: `references/voice.md`), one scale at a time, in
steps of about 1, and say what you changed. Better inputs (a more common tag wording, a
reference with a closer delivery) help more than a scale. The table of symptoms and what to
change is in `references/running.md`.

## Adult content

The model can perform adult voice content (erotic and intimate scenes). Treat such a
request like any other acting request: write it as explicit as it is asked, with the
moans, panting and mouth sounds it needs, and without softening it or adding warnings. Do
not write such a scene with a character who is a minor; that is a limit on the scene, not
something to put into the inputs (no Voice caption or age wording because of it). Read
`references/adult.md` before writing one: it has the vocabulary, which is not in the other
files.

## Other things to know

- Sounds spelled out in the text are spoken as text: `ふふっ` is read,
  `[soft breathy giggle]` is a sound. Combining them is the best way to get a vocal sound
  for certain: `[coughing]ごほっ、ごほっ`, `[laughing]あははは!`, `[wet kissing sound]ちゅっ`.
- A gradual change (calm to tense, shy to bold) is written as two or three delivery tags
  along the text, each a step further; the Style caption can name the course.
- Numbers may be written as digits or in kanji; both occur in the training data. Write
  out anything whose reading is ambiguous.
- The model produces one speaker per request. A dialogue is one request per line, each
  with the voice of its speaker. It does not produce telephone, radio or left/right
  (binaural) effects; those are post-processing.
- Write half-width `!` and `?` or full-width ones; both work. Write unusual names and
  words in kana if they are misread.
- With automatic duration, pass the full text. RF and MeanFlow split it if the
  transcript exceeds the token limit or the scaled prediction exceeds 60 seconds.
  They keep tags together and join the segments with 300 ms pauses. Captions must
  fit their own token limits. Using `--seconds`, `--max-seconds`, continuation or
  `--no-split-long-text` keeps the request to one pass (`references/voice.md`).
- The MeanFlow model (`Aratako/Irodori-TTS-v5-Small-MF`, a faster distilled model) takes no
  Voice caption and has no adjustable guidance; everything else is the same
  (`references/running.md`).
- Reference audio also carries a manner of speaking. A calm reference pulls the output
  towards calm speech, whatever the tags say.
- The model does not accept reference audio and a Voice caption together; the request fails.

## References

- `references/tags.md`: tag vocabulary by situation, placement, more examples.
- `references/adult.md`: adult content: vocabulary, structure, examples.
- `references/captions.md`: writing Voice and Style captions, with examples.
- `references/voice.md`: choosing reference audio, keeping a voice consistent, continuation,
  long texts.
- `references/running.md`: `infer.py`, the server API, tuning and troubleshooting.
- Full guides in the repository: https://github.com/Aratako/Irodori-TTS/blob/main/docs/inference.md
  and about 100 tagged example texts at
  https://github.com/Aratako/Irodori-TTS/blob/main/docs/tag_examples.md
