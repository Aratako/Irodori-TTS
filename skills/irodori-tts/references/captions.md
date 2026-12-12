# Voice and Style captions

Captions are free text, in English or Japanese. Neither language is known to work better;
use the one you describe sounds in more precisely. No template is required. One or two
sentences are enough: name the two or three aspects that matter for this line, not all of
them. A caption has a limit of 256 tokens; a longer one is an error.

Keep the two apart:

- **Voice caption: who speaks.** What stays the same whatever is said: gender and age
  impression, pitch, resonance, texture.
- **Style caption: how this utterance is spoken.** Emotion, kind of speech, pace, volume,
  intonation, how it starts and ends.

"Angry" in a Voice caption or "deep male voice" in a Style caption works poorly.

Write a Voice caption only when the user has described a voice; it is not needed for a good
result, and one that does not fit the tags and the Style caption of the request tends to
make the audio noisy. Keep it to what the user said. A Voice caption is a voice source of its own: do not give one together with reference audio.
A Style caption works with reference audio, with a Voice caption, or alone.

## Voice caption

Name, in this order of importance: who (young woman, adult man, elderly), pitch (high,
mid-high, mid, low, deep), resonance (bright, light, airy, warm, full, dark, nasal), texture
(clear, smooth, soft, breathy, husky, raspy).

```text
A high-pitched, youthful feminine voice with a bright, clear resonance and a smooth texture.
A deep, low-pitched adult masculine voice with chest resonance and a slightly raspy texture.
young adult female, mid-high pitch, soft, airy resonance, smooth, lightly breathy texture
明るく澄んだ響きを持つ、高めの若い女性の声。濁りのない、なめらかでクリアな質感。
低めの音域を持つ成人男性の声。響きは重厚で温かみがあり、かすかな掠れが混じっている。
落ち着いた低めの大人の女性の声でお願いします。温かみのある響きで、なめらかな質感に。
```

A trait such as "energetic", "gentle" or "cool" that the user attaches to a character is
mostly manner: put its sound into the Voice caption (bright, light, firm; soft, warm; low,
dark) and the manner itself into the Style caption and the tags of each line.

Do not name real people, characters or voice actors: the model does not know names, only
descriptions of sound. Describe the voice you have in mind instead.

A caption does not pin down one speaker; each seed gives another voice that fits. To keep a
voice, reuse a generated result as reference audio (`voice.md`).

## Style caption

Cover what matters for the line: emotion and attitude; kind of speech (narration,
conversation, character performance, close and intimate talk); pace and rhythm; volume and
energy; intonation; articulation; the course of the utterance.

```text
A calm, composed narrative performance delivered at a steady moderate pace with crisp articulation and natural phrasing.
An animated, cheerful, friendly conversational delivery with a bouncy rhythm and expressive pitch variation.
A slow, hushed, tender delivery with a brief pause after the first word, ending on a gentle, questioning rise.
panicked, urgent, tense, fast pace, loud, forceful projection, wide pitch swings, sharp breath between clauses
落ち着いた、淡々としたナレーション。中程度の速度と音量を保ち、明瞭に、一定のリズムで語る。
明るく親しみやすい、快活な話し方。弾むようなリズムで抑揚を豊かに使い、最後は丁寧に結ぶ。
控えめで内気な様子が伝わる、静かな語り口。ためらいがちなリズムで、最後は消え入るように音量を落とす。
```

## Caption and tags together

The Style caption sets the overall performance; tags fix where things happen. A caption
may describe a course ("starts startled, then breaks into laughter"), but the text must
carry the matching tags at those places. They must agree: a cheerful caption over text tagged `[weary, breathy]` gives an unclear result. A
Style caption does not replace tags: text without tags still tends to come out flat.

| Want | Voice | Style caption | Text |
| --- | --- | --- | --- |
| "A calm, low male narrator" | Voice caption: adult man, low, warm, smooth | calm narration, steady pace | `[calm, measured narration]…[pause]…` |
| "A lively line in this voice" + recording | reference audio | bright, bouncy, expressive pitch | `[cheerful and animated]…<emphasis>…</emphasis>…[breathy giggle]…` |
| "A bedside whisper" (no voice described) | none | slow, hushed, tender, close | `<whisper>[tender, breathy]…[soft inhale]…</whisper>` |
