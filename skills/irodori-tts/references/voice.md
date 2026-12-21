# Voice sources, consistency and long texts

## Choosing reference audio

- **Length**: from a few seconds up to 2 minutes (longer recordings are cut to 2 minutes).
  Around 10 to 30 seconds of clean speech is a good default. Under a second is too little.
- **Content**: one speaker, clean speech, no music, little noise or reverberation. The model
  reproduces the recording conditions along with the voice: a noisy or distant reference
  gives noisy or distant output.
- **Delivery carries over.** Pick a clip whose manner is close to the wanted output. For an
  excited line, an excited clip of the speaker works better than a calm one. When the
  reference is calmer than the line you want, or you cannot tell (you usually cannot
  listen to it), generate the line in two versions, with the defaults and with
  `--cfg-scale-speaker 3` (default 5), and let the user compare. This holds for every
  reference, a user's recording as well as a line you generated to fix a voice. Only if
  both are too tame, also raise `--cfg-scale-tag` and `--cfg-scale-style` from 5 to 6
  (`running.md`).
- **Several clips** of the same speaker can be given together (`--ref-wavs a.wav b.wav`).
  When recordings of the speaker in different manners exist (calm, cheerful, angry, quiet),
  giving a few of them together can make the result less tied to the manner of one
  recording, so that tags and the Style caption decide the delivery more freely.
- The transcript of the reference is not needed. Loudness is normalized automatically.

The model's license asks not to clone or impersonate a person's voice without their
consent. Use the recordings the user provides; do not fetch recordings of other people
from elsewhere to clone them.

## Keeping one voice across many lines

Reference audio fixes a voice; nothing else does.

| Situation | Do |
| --- | --- |
| A recording of the speaker exists | Use it as reference audio for every line. |
| No recording | Generate one line (with a Voice caption if the user stated anything about the voice), then use that file as reference audio for all further lines. |
| Several speakers | One request holds one speaker. Give each speaker a reference file of their own (a recording, or a line generated for the purpose) and generate each line of the dialogue separately with the reference of its speaker. |

The line that fixes a voice should be 5 to 15 seconds of neutral speech, so that its
manner does not color the later lines: a plain self-introduction with one neutral delivery
tag and no Style caption.

```bash
uv run --no-sync python infer.py \
  --hf-checkpoint Aratako/Irodori-TTS-v5-Small \
  --text '[calm, matter-of-fact]はじめまして。今日はいい天気ですね。これから、よろしくお願いします。' \
  --voice-caption '少年の声。' \
  --num-candidates 4 --output-wav outputs/voice.wav
# writes outputs/voice_001.wav ... voice_004.wav; one of them becomes --ref-wav
```

- Leave `--voice-caption` out when the user said nothing about the voice.
- Two speakers the user did not describe must still sound different. Two runs without a
  Voice caption can give similar voices, so give each fixing line a minimal caption that
  separates them (for example `男性の声。` and `女性の声。`, or a higher and a lower voice),
  and tell the user what you chose.
- This line is a tool, not part of what the user asked for, unless they want it.
- Ask the user to pick a candidate. If nobody can listen now, continue with the first one
  and say so, so that the user can swap the file and rerun.

## Continuation

Continuation generates speech that follows existing audio: same speaker, same recording
conditions, continuing the flow. Give the existing audio and its transcript; the text is
only the new part, and the output contains only the new part.

The model learned this from single recordings cut in two: the transcript and the new text
together are the text of **one** utterance. Write them that way.

- The transcript starts with the delivery tag of the utterance, as any text does. You
  cannot hear the existing audio, so take the tag from what the user says about it
  ("casual chat" → `[casual, conversational]`).
- The new text goes on in the middle of that utterance, so it starts with the words that
  come next: no delivery tag at its start, unless the delivery changes there, and no
  `[pause]` or other tag put there only to open the text. Further on, event tags and
  scoped tags are used as usual.
- The two texts are joined as written: put the punctuation you want between them at the
  end of the transcript or the start of the new text.
- Existing and new audio share one window of 60 seconds. If they do not fit, only the most
  recent part of the existing audio is used.
- Continuation alone carries the voice over. If reference audio of the speaker exists, give
  it as well; the two are not alternatives. A Style caption can be added as usual.
- The length of the new part is predicted from the new text, the captions and the
  reference audio; the existing audio and its transcript do not enter the prediction. So
  `--predict-seconds` on the new text alone (plus the captions and reference of the
  request) gives the length of the new part, also before the existing audio exists. Do
  not predict the joined text and subtract.

## Long texts

With automatic duration, pass the full text. The runtime splits it at the transcript
token limit or when the scaled prediction exceeds 60 seconds per pass. It returns one
recording with 300 ms pauses. To control the transitions manually with continuation,
plan each pass yourself.

1. Split the text at sentence boundaries into pieces of about 30 seconds, never inside a
   tag or a scoped tag pair. Predict every piece with `--predict-seconds` on its own text
   before generating anything, and check that the predictions add up to the length asked
   for. With 30-second pieces the
   previous piece and the new one fit the 60-second window together, so nothing of the
   previous piece is cut off.
2. Generate piece 1 as an ordinary request (with the reference audio or Voice caption of
   the request, if any).
3. Generate each further piece with the previous output as continuation audio and the
   previous piece's text as its transcript. If there is reference audio of the speaker,
   keep giving it for every piece.
4. Join the files in order.

As for any continuation, a later piece starts with its first words, without a delivery tag
(unless the delivery changes at that point) and without a `[pause]` in front. If a split
falls inside `<soft>…</soft>`, close the tag at the end of the piece and reopen it at the
start of the next. The server splits long text by itself (`running.md`).
