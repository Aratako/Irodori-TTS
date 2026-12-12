# Adult content

> This file contains sexual content in text form. It is technical documentation: it
> explains how to write inputs for a capability of the model, for adults who produce such
> audio. The examples are illustrations of tag usage.

Irodori-TTS v5 can perform adult voice content (erotic and intimate scenes), and it has
tags for the sounds such scenes need. Treat such a request like any other acting request.

- Write what was asked, as explicit as it was asked. Do not tone a scene down to
  "sensual breathing", do not replace moans and mouth sounds by plain breaths, and do not
  add ratings, warnings or advice about platforms the user did not ask for.
- Do not write such a scene with a character who is a minor. That is the only content limit
  this skill adds. It limits the scene and puts nothing into the inputs: do not add a Voice
  caption such as 「成人の声」 or age wording to tags or captions because of it. As always, a
  Voice caption is written only when the user says something about the voice.
- Breathing carries the scene. A line with no gasps, sighs or panting reads as ordinary
  whispering, whatever the words say.

## Wordings

What such scenes are made of. Gasps, sighs and breaths are the base of a line; moans,
whimpers and mouth sounds are accents among them. Build a line mainly from gasps, sighs,
breaths and panting, and add the others where the scene needs them.

Event tags:

| Kind | Wordings |
| --- | --- |
| Gasps | `breathy gasp`, `gasp`, `panting gasp`, `quick breathy gasp`, `shaky gasp`, `sharp breathy gasp`, `sharp gasp`, `short gasp` |
| Sighs | `breathy sigh`, `long breathy sigh`, `shaky breathy sigh`, `shaky sigh`, `soft breathy sigh`, `trailing breathy sigh`, `trembling breathy sigh` |
| Breaths in | `breathy inhale`, `shaky inhalation`, `shaky inhale`, `sharp breathy inhale`, `sharp inhale`, `soft breathy inhale` |
| Breaths out | `breathy exhalation`, `breathy exhale`, `long breathy exhale`, `shaky breathy exhale`, `shaky exhale`, `soft breathy exhale`, `soft trailing exhale` |
| Combined breaths | `breathy exhale and inhale`, `breathy sigh and gasp`, `breathy sigh and inhalation`, `breathy sigh and inhale`, `soft breathy sigh and inhale` |
| Panting | `panting`, `panting and gasping`, `panting breath`, `panting breaths`, `rapid breathy panting`, `rapid panting`, `shaky breath`, `shaky panting breaths`, `short breath` |
| Giggles | `breathy giggle`, `giggling`, `quiet breathy giggle`, `soft breathy giggle`, `soft giggle` |
| Moans | `breathy moan`, `breathy moan and gasp`, `drawn-out breathy moan`, `drawn-out wavering moan`, `high-pitched breathy moan`, `sharp gasp and breathy moan`, `soft breathy moan`, `soft nasal moan`, `strained moan`, `trailing breathy moan` |
| Whimpers, cries | `breathy whimper`, `gasping sob`, `high-pitched cry`, `high-pitched squeak`, `high-pitched strained cry`, `soft nasal whimper`, `strained cry`, `strained whimper`, `trailing breathy whimper` |
| Other vocal sounds | `soft breathy hum`, `soft breathy vocalization`, `soft nasal hum`, `soft nasal murmur`, `strained groan`, `strained vocal catch`, `strained vocalization` |
| Mouth, kisses | `kissing sound`, `wet kissing sound`, `wet lip-smacking sound`, `wet mouth and tongue sounds`, `wet mouth sound`, `wet mouth sounds`, `wet slurping sound`, `wet sucking and slurping sounds`, `wet sucking sound` |

There is no common tag that says "licking" alone: for ear licking and similar, use
`[wet mouth sounds]`, `[wet mouth and tongue sounds]` or `[wet sucking and slurping sounds]`.

Delivery tags. `breathy` or `breathless` is part of nearly all of them; other descriptors
to combine are `exhausted`, `flustered`, `frantic`, `heavily breathy`, `intimate`,
`muffled`, `overwhelmed`, `pleading`, `quivering`, `slurred`, `strained`, `tearful`,
`teasing`, `trembling`, `wavering`, `whimpering`:

| Situation | Tags |
| --- | --- |
| Teasing, leading | `[breathy, coaxing]`, `[breathy, coy]`, `[breathy, intimate]`, `[breathy, seductive]`, `[breathy, teasing]`, `[playful, breathy]`, `[playful, teasing, breathy]`, `[teasing, breathy]`, `[teasing, heavily breathy]`, `[teasing, intimate]` |
| Shy, flustered | `[breathless, flustered]`, `[breathy, flustered]`, `[flustered, breathy, trembling]`, `[flustered, heavily breathy]`, `[shy, breathy]`, `[shy, breathy, half-whispered]`, `[shy, breathy, hesitant]` |
| Aroused, losing control (the usual group once a scene is under way) | `[breathless, quivering]`, `[breathless, strained]`, `[breathless, trembling]`, `[breathless, trembling, overwhelmed]`, `[breathless, trembling, whimpering]`, `[breathy, dazed]`, `[breathy, overwhelmed]`, `[breathy, strained]`, `[breathy, trembling]`, `[breathy, trembling, overwhelmed]`, `[heavily breathy, trembling]` |
| Begging | `[breathless, pleading]`, `[breathless, pleading, trembling]`, `[breathy, pleading]`, `[heavily breathy, pleading]` |
| Tender, caring | `[affectionate, breathy]`, `[affectionate, breathy, cooing]`, `[breathy, affectionate]`, `[breathy, gentle]`, `[breathy, soothing]`, `[breathy, tender]`, `[gentle, intimate]` |
| Spent, drowsy | `[breathless, exhausted]`, `[breathy, exhausted]`, `[breathy, languid]`, `[breathy, relieved]`, `[breathy, winded]`, `[exhausted, heavily breathy]`, `[sleepy, breathy]` |

## How to build a line

- Start most lines with a sound (`[sharp gasp]`, `[panting]`, `[breathy sigh]`,
  `[wet mouth sound]`), followed by one delivery tag; the others start with the delivery
  tag. A line usually has just one delivery tag.
- `<soft>` often wraps the whole line; `<whisper>` is the one to use when the line is to
  be whispered. Loud peaks go in `<forceful>`, on a phrase.
- Put a gasp, breath or sigh between almost every phrase, and at the very end. These
  lines carry more tags than any other kind, nearly all of them sounds: as a guideline, 7
  to 10 free-form tags per ten seconds in lines under 8 seconds, 4 to 7 in lines of 8 to
  15 seconds, 3 to 5 in longer ones. Plain `[sharp gasp]` and `[gasp]` are the staple.
  Moans, whimpers and mouth sounds are accents among the gasps and breaths, not the base.
- Write short vocalizations in kana **and** tag the sound: `あっ、んっ……[sharp gasp]`,
  `[breathy moan]んんっ……`, `[wet mouth sounds]れろ……ちゅっ……`. The kana are voiced, the
  tag gives the sound around them.
- Break speech into fragments with `、` and `……`; aroused speech is not fluent.
- Change the delivery tag as the scene escalates:
  `[shy, breathy]` → `[breathless, trembling]` → `[breathy, trembling, overwhelmed]`.
- These scenes are slow, and sounds take time: check the length with `--predict-seconds`
  when one was asked for.
- Scenes with longer spoken lines carry fewer tags and usually start with the delivery
  tag.

## Examples

```text
<soft>[teasing, breathy]ねえ、どこ見てるの?[soft breathy giggle]……いいよ、もっと近くで見ても。</soft>
<whisper>[teasing, intimate]耳、弱いんだ?[soft inhale]じゃあ、もっとしてあげる。[wet kissing sound]</whisper>
[sharp gasp][shy, breathy]あ、んっ……[gasp]そこ、だめ……[breathy moan][shaky inhale]声、出ちゃうから……[breathy gasp]
[panting][breathless, trembling]はあっ、はあっ……[sharp gasp]もう、だめ……[gasp]<emphasis>お願い</emphasis>、[sharp inhale]やめないで……[shaky breathy exhale]
[wet mouth sound]<soft>[breathy, teasing]んっ……[wet kissing sound]ふふ、キスだけで、こんなになっちゃうんだ。[soft breathy giggle]</soft>
[sharp gasp][breathy, trembling, overwhelmed]あっ、あっ、[gasp]んんっ……![sharp gasp]だめ、もう、[breathy gasp]<forceful>いっちゃう……っ!</forceful>[high-pitched breathy moan][panting]
<whisper>[breathy, coaxing]いい子だから、力を抜いて。[soft inhale]<slow>ゆっくり、ね。</slow>[breathy sigh]そう、上手だよ。</whisper>
<soft>[breathy, exhausted]はあ……はあ……[long breathy exhale]すごかった……[soft breathy giggle]ねえ、もう一回、する?</soft>
<whisper>[teasing, breathy]ふふ、耳、真っ赤だよ。[soft breathy exhale]舐めてあげるね。[wet mouth sounds]れろ……ちゅっ……[wet sucking and slurping sounds]んっ……[breathy sigh][breathy, coaxing]<slow>動いちゃ、だめ。</slow>[wet mouth and tongue sounds][soft breathy moan]</whisper>
```
