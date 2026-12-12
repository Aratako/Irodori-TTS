# Tag examples

Examples of text with tags for Irodori-TTS v5, grouped by use. Copy one and change the words, or
use them to see where tags go and how many a line needs. The rules for writing tags are in the
[inference and control guide](inference.md#tags).

The examples follow how tags are used in the training data:

- A line usually starts with a **delivery tag**: two or three descriptors separated by commas, such
  as `[calm, measured narration]` or `[shy, breathy]`. A single word such as `[angry]` is less
  typical.
- **Event tags** such as `[soft inhalation]`, `[pause]` or `[soft breathy giggle]` stand at the start
  of a line, at its end, or after `、`, `…` and `。`, not in the middle of a word.
- How many tags depends on the kind of speech and on the length; short lines are denser. For
  a line of about ten seconds: one or two tags for narration and casual talk, three or four
  for character acting and for close-mic and whispered speech, five or six, nearly all of
  them sounds, for adult scenes.
- Tags are written in English.

## Basic shapes

The forms that most tagged lines take. The other sections are variations of these.

| What it shows | Text |
| --- | --- |
| One delivery tag at the start | `[calm, matter-of-fact]明日の会議は、十時からに変更になりました。` |
| Delivery tag, then a breath at a sentence break | `[gentle, reassuring]大丈夫だよ。[soft inhalation]ゆっくりでいいから、話してみて。` |
| `<soft>` around the whole line, delivery tag inside it | `<soft>[tender, breathy]おかえりなさい。[soft breathy sigh]今日も一日、お疲れさま。</soft>` |
| Delivery tag and one emphasized word | `[cheerful and enthusiastic]見て見て、<emphasis>ついに</emphasis>完成したんだよ!` |
| A sound first, then the delivery tag | `[soft breathy giggle][playful, teasing]もう、また寝坊したの?` |
| A sound in the middle, then a new delivery tag | `[calm, composed]大丈夫、落ち着いて。[sharp gasp][startled, breathy]……待って、今の音、なに?` |

## Narration and reading

Few tags: one delivery tag for the tone, pauses and an occasional breath.

| What it shows | Text |
| --- | --- |
| Calm narration with a pause | `[calm, measured narration]その夜、町には雪が降りはじめた。[pause]誰も、まだ気づいていなかった。` |
| Reminiscent narration | `[calm, reflective narrative tone]祖母の家の縁側には、いつも古い風鈴が下がっていた。[soft inhalation]夏が来るたびに、私はあの音を思い出す。` |
| Serious narration with an emphasized phrase | `[serious, composed narrative tone]事件から三年が過ぎた。[brief pause]だが、真相を知る者は、<emphasis>いまだに一人も</emphasis>現れていない。` |
| Tense narration with several pauses | `[serious, dramatic narration]扉の向こうから、足音が近づいてくる。[long pause]一歩、また一歩。[tense pause]<slow>そして、音は止まった。</slow>` |
| Bedtime-story reading | `<soft>[calm, gentle narrative tone]むかしむかし、山のふもとの小さな村に、一匹の子ぎつねが住んでいました。[pause]子ぎつねは、毎晩お月さまを見上げるのが大好きでした。</soft>` |
| Somber narration | `[calm, somber narrative tone]手紙は、結局出されないまま、引き出しの奥にしまわれた。[soft exhalation]彼がそれを読むことは、もうない。` |
| News reading | `[composed, professional newsreading tone]続いて、天気予報です。明日は全国的に晴れますが、[brief pause]北日本では午後から雲が広がる見込みです。` |
| Warm introduction | `[warm, smiling tone]この港町では、毎年春になると、<emphasis>色とりどりの</emphasis>旗が通りを飾ります。[soft inhalation]古くから続く、船乗りたちの祭りの合図です。` |
| First-person prose: a monologue, then narration | `[weary, resigned]やれやれ、また面倒なことになった。[soft sighing exhale][calm, measured narration]僕は肩をすくめて、もう一度階段を上りはじめた。` |
| Plain reading without tags, for comparison | `図書館の三階には、誰も借りたことのない本だけを集めた棚がある。司書はそれを、静かな棚と呼んでいた。` |

## Conversation and talk

Conversational delivery tags, hesitations, chuckles, `<emphasis>` and `<fast>`.

| What it shows | Text |
| --- | --- |
| Thinking aloud in casual talk | `[thoughtful, conversational]うーん、そうですね、[brief pause]最近はあんまり外食しなくなったんですよ。自分で作るほうが<emphasis>楽しく</emphasis>なってきちゃって。` |
| Chuckles in the middle of an anecdote | `[amused, smiling tone]いや、それがね、[breathy chuckle]駅まで行ってから財布を忘れたことに気づいたんですよ。[light chuckle]もう笑うしかなくて。` |
| A fast phrase and an emphasized word | `[casual, conversational]この前おすすめしてもらった映画、観ましたよ。[soft inhalation]<fast>いやもうほんとに最初の十分で</fast>引き込まれちゃって、<emphasis>めちゃくちゃ</emphasis>良かったです。` |
| Hesitation and filler sounds | `[thoughtful, hesitant]それは、えっと、[brief hesitation]なんて言えばいいのかな。[drawn-out thinking hum]うーん、[brief pause]好きというより、落ち着く、に近いかもしれないです。` |
| Polite, cheerful host | `[cheerful, polite, smiling tone]本日はお越しいただき、ありがとうございます。お話を伺えるのを<emphasis>とても</emphasis>楽しみにしていました。` |
| Looking back with a light chuckle | `[reflective, casual]まあ、若いころは勢いだけでやってたんですよね。[soft breathy chuckle]今思うと、<emphasis>よく続いたな</emphasis>って。` |
| Surprised laughter | `[animated, conversational]え、ちょっと待ってください、[laughing]それ本当ですか?[quick breath]<emphasis>全然</emphasis>知らなかった!` |
| Radio style with a lip smack and a breath | `[calm, conversational]じゃあ、次のお便りを読みますね。[lip smack][audible inhalation]「いつも楽しく聴いています」[brief pause]ありがとうございます。` |

## Character acting and emotions

A delivery tag that names the emotion, with breaths and sounds that fit it.

| What it shows | Text |
| --- | --- |
| Joy | `[cheerful and energetic]やったあ!<emphasis>合格</emphasis>だって![breathy giggle]ねえ、信じられる?` |
| Rage, then a low threat | `[furious, shouting]<forceful>ふざけるな!</forceful>[sharp inhale][low, menacing]……二度と、その名前を口にするな。` |
| Sadness, tearful voice | `[tearful, trembling]ごめんね……[shaky inhale]ちゃんと、さよならも言えなくて……[choked sob]` |
| Surprise and confusion | `[sharp gasp][startled, breathy]えっ、うそ……![flustered, stammering]な、なんでここにいるの?` |
| Shyness | `[shy, hesitant]あの、これ……[soft inhalation]よかったら、受け取ってほしいな、って。` |
| Fear, ending in a whisper | `[fearful, trembling]だ、誰か……いるの?[shaky inhale]<whisper>お願い、返事をして……</whisper>` |
| Exhaustion | `[long weary sigh][weary, breathy]<slow>はあ、</slow>今日はもう無理……。一歩も動きたくない。` |
| Quiet determination | `[serious, composed]わかった。[brief pause][quietly determined]ここから先は、私ひとりで行く。` |
| Smug teasing | `[playfully smug]ふふん、だから言ったでしょ?[soft breathy giggle]私の勝ちだね。` |
| Hiding embarrassment | `[flustered, defensive]べ、別にあなたのために作ったわけじゃないんだから![flustered, stammering]あ、余っただけ、なんだからね……` |
| Commanding | `[stern, commanding]全員、持ち場につけ。[brief pause]<forceful>これは訓練ではない!</forceful>` |
| Gentle reassurance | `<soft>[gentle, reassuring]怖かったね。[soft inhalation]もう大丈夫、私がそばにいるから。</soft>` |
| Nostalgia | `[wistful, breathy]あのころは、毎日が永遠に続くと思ってた。[soft breathy sigh]……懐かしいな。` |
| Irritation, then giving up | `[exasperated]だから、何度言えばわかるの![soft sighing exhale][weary, resigned]……もういい、好きにして。` |
| A shout, then out of breath | `[shouting]<forceful>いっけええええ!</forceful>[panting][breathless, strained]はあ、はあ……やった、届いた……!` |
| Theatrical villain | `[breathy scoff]ふん、[confident, theatrical]面白い。ならば見せてみろ、<forceful>お前の覚悟とやらを!</forceful>` |

## Changing the delivery within a line

A new delivery tag applies from where it stands, often after a pause or a sound.

| What it shows | Text |
| --- | --- |
| Narration and a quoted line, back and forth | `[calm, measured narration]彼は足を止め、振り返った。[pause][cheerful and animated]「なあ、競争しようぜ!」[pause][calm, measured narration]返事を待たずに、もう走り出していた。` |
| Casual talk turning into sudden panic | `[casual, conversational]で、その書類なんだけど、[sharp gasp][panicked, breathless]<fast>あっ、待って、提出って今日までじゃない?</fast>` |
| A joke turning serious | `[cheerful and playful]なーんてね、冗談だよ。[pause][serious, hushed tone]……でも、半分は本気。` |
| Anger turning into tears | `[furious, shouting]<forceful>どうして黙ってたの!</forceful>[shaky inhale][tearful, trembling]……心配、したんだから。` |
| Composure breaking into laughter | `[serious, composed]では、結果を発表します。[brief pause][laughing through speech]……ごめん、だめだ、顔見たら笑っちゃう。` |
| A whisper, then a normal voice | `<whisper>[hushed, breathy]ねえ、起きてる?</whisper>[pause][gentle, breathy]……なんだ、寝ちゃったのか。` |
| Worn out, then suddenly lively | `[weary, breathy]もう歩けない……[sharp inhale][cheerful and eager]えっ、アイス買ってくれるの?行く行く!` |
| A slightly firmer tone for the second sentence | `[calm, contemplative]確かに、彼の言うことにも一理ある。[soft exhalation][slightly firmer]だが、それでも私は反対だ。` |

## Non-verbal sounds

Breaths, laughter, crying, pauses and other sounds. Coughs, yawns and throat clearing are rare in the training data and less reliable.

| What it shows | Text |
| --- | --- |
| Breathing in | `[calm, composed]では、[soft inhalation]始めましょうか。` |
| Sigh | `[breathy sigh][weary, resigned]まったく、しょうがないなあ。` |
| Gasp | `[sharp gasp][startled, breathy]びっくりした……!いつからそこにいたの?` |
| Panting | `[panting][breathless, strained]はあ、はあ……ま、間に合った……[long shaky exhalation]` |
| Giggle | `[cheerful and playful]えへへ、[soft breathy giggle]ばれちゃった?` |
| Chuckle | `[amused, smiling]なるほどね。[soft breathy chuckle]君らしい答えだ。` |
| Laughing out loud | `[laughing]あははっ、[cheerful and animated]なにそれ、おかしすぎる!` |
| Sniffling and sobbing | `[sniffle][tearful, trembling]だって……[sobbing gasp]だって、ほんとに嬉しかったんだもん……` |
| A long pause | `[calm, measured narration]答えは、[long pause]<emphasis>ノー</emphasis>だった。` |
| A thinking hum | `[soft thinking hum][thoughtful, casual]そうだなあ、[brief pause]じゃあ、海にしようか。` |
| Yawn | `[long breathy yawn][sleepy, breathy]ふわあ……おはよう。もう朝?` |
| Clearing the throat | `[deliberate throat clear][serious, composed]えー、それでは、開会の挨拶を申し上げます。` |
| Shriek | `[high-pitched startled shriek]きゃあっ![shaky gasp][flustered, breathless]む、虫!虫がいる!` |
| Gulp | `[tense, hushed]ここが、例の部屋……[audible gulp]本当に、開けるの?` |
| Cough | `[coughing][weak, breathy]ごほっ、ごほっ……ごめん、ちょっと風邪気味で。` |

## Scoped tags

`<soft>` and `<whisper>` usually enclose a whole line, `<emphasis>` and `<stress>` one or two words, `<slow>`, `<fast>` and `<forceful>` a phrase.

| What it shows | Text |
| --- | --- |
| `<emphasis>`: one word | `[calm, matter-of-fact]締め切りは<emphasis>金曜日</emphasis>です。月曜日ではありません。` |
| `<soft>`: the whole line | `<soft>[gentle, breathy]眠れないの?[soft inhalation]じゃあ、少しだけお話ししようか。</soft>` |
| `<whisper>`: the whole line | `<whisper>[hushed, breathy]ここだけの話なんだけど、[soft inhale]あの二人、付き合ってるらしいよ。</whisper>` |
| `<slow>`: one phrase | `[calm, reassuring]いいですか、<slow>ゆっくり、深く、</slow>息を吸ってください。` |
| `<fast>`: one phrase | `[flustered, breathless]<fast>ごめんごめんごめん、今すぐ行くから!</fast>あと五分だけ待ってて!` |
| `<forceful>`: one sentence | `[stern, commanding]何度でも言う。<forceful>絶対に、あきらめるな!</forceful>` |
| `<stress>`: one contrasted word | `[calm, matter-of-fact]私が頼んだのは<stress>赤</stress>で、青じゃないんです。` |
| `<soft>`: the second half only | `[cheerful and reassuring]よく頑張ったね!<soft>……本当に、えらいよ。</soft>` |
| Nested: `<slow>` and `<emphasis>` inside `<soft>` | `<soft>[weary, resigned]<slow>全部、もう、</slow>どうでもよくなっちゃった。[soft breathy sigh]<emphasis>ほんの少し</emphasis>だけ、休ませて。</soft>` |
| Nested: `<fast>` and `<emphasis>` inside `<forceful>` | `[urgent, commanding]<forceful><fast>逃げろ、早く!</fast>橋が<emphasis>落ちる</emphasis>ぞ!</forceful>` |

## Close-mic and whispered speech

Lines spoken close to the listener: `<soft>` or `<whisper>` around the whole line, a
breathy delivery tag and frequent breaths.

| What it shows | Text |
| --- | --- |
| Whispered greeting | `<whisper>[gentle, intimate]こんばんは。[soft inhale]今日も一日、よく頑張りましたね。</whisper>` |
| Start of an ear-cleaning scene | `<soft>[gentle, breathy]それじゃあ、耳かき、はじめていきますね。[soft inhalation]<slow>力を抜いて、</slow>楽にしていてください。[soft breathy exhale]</soft>` |
| Teasing | `[soft breathy exhale]<soft>[teasing, breathy]ふふ、くすぐったい?[soft breathy giggle]動いちゃだめだよ。</soft>` |
| Putting someone to sleep, with a long pause | `<whisper>[tender, breathy]<slow>目を閉じて……[long pause]ゆっくり、息を吐いて……</slow>[soft breathy exhalation]そう、上手。</whisper>` |
| Pampering | `<soft>[affectionate, breathy]お疲れさま。[soft inhale]ほら、こっちにおいで。[breathy sigh]頭、なでてあげる。</soft>` |
| Countdown | `<whisper>[gentle, soothing]<slow>じゅう……きゅう……はち……</slow>[soft inhale]だんだん、まぶたが重くなってきます。</whisper>` |
| Starting with a giggle | `[soft breathy giggle]<soft>[playful, teasing, breathy]あれ、顔が赤いよ?[soft inhale]もしかして、照れてるの?</soft>` |
| Just woken up | `<soft>[sleepy, breathy]ん……[soft nasal hum]おはよう。[long breathy yawn]あと五分だけ、このままでいさせて……</soft>` |
| Comforting | `<soft>[tender, breathy]泣いてもいいんだよ。[soft inhalation]<slow>ずっと、</slow>ここにいるから。[soft breathy sigh]</soft>` |
| Close to the ear | `<whisper>[breathy, intimate]ねえ、聞こえる?[audible breath]こんなに近くで話すの、はじめてだね。[soft breathy giggle]</whisper>` |

## NSFW

Adult content, text only. The same structure as the previous section with a denser use of breaths and vocal sounds.

> This section contains sexual content in text form. It is included as technical
> documentation of how the model's tags are used for this kind of speech.

| What it shows | Text |
| --- | --- |
| Inviting | `<soft>[teasing, breathy]ねえ、どこ見てるの?[soft breathy giggle]……いいよ、もっと近くで見ても。</soft>` |
| Ear teasing with a kiss sound | `<whisper>[teasing, intimate]耳、弱いんだ?[soft inhale]じゃあ、もっとしてあげる。[wet kissing sound]</whisper>` |
| Bashful, with moans | `[shy, breathy]あ、んっ……[sharp gasp]そこ、だめ……[breathy moan][breathy, pleading]声、出ちゃうから……` |
| Hesitant | `[breathy, flustered]ま、待って……[shaky gasp]まだ、心の準備が……[soft breathy moan]んんっ……` |
| Breathless pleading | `[breathless, trembling]はあっ、はあっ……[sharp gasp]もう、だめ……[breathy, pleading]<emphasis>お願い</emphasis>、やめないで……[shaky breathy exhale]` |
| Afterwards | `<soft>[breathy, exhausted]はあ……はあ……[long breathy exhale]すごかった……[soft breathy giggle]ねえ、もう一回、する?</soft>` |
| Kissing | `[wet mouth sound]<soft>[breathy, teasing]んっ……[wet kissing sound]ふふ、キスだけで、こんなになっちゃうんだ。[soft breathy giggle]</soft>` |
| Climax | `[breathy, trembling, overwhelmed]あっ、あっ、んんっ……![sharp gasp]だめ、もう、<forceful>いっちゃう……っ!</forceful>[high-pitched breathy moan][panting]` |
| Coaxing | `<whisper>[breathy, coaxing]いい子だから、力を抜いて。[soft inhale]<slow>ゆっくり、ね。</slow>[breathy sigh]そう、上手だよ。</whisper>` |
| Teasing, then giving in | `[playful, teasing, breathy]あれ、もう我慢できないの?[soft breathy giggle]<soft>[breathy, intimate]しょうがないなあ……いいよ、おいで。</soft>` |

## Long texts

30 to 40 seconds each, with tags spread over the text.

| What it shows | Text |
| --- | --- |
| Narration | `[calm, reflective narrative tone]駅前の時計台は、私が生まれるずっと前から、五分だけ遅れている。[pause]町の人は誰もそれを直そうとしない。待ち合わせには五分遅れて来るのが、この町の礼儀だからだ。[soft inhalation]けれど、あの日だけは違った。[brief pause]<slow>時計は、ぴたりと正しい時刻を指していた。</slow>[long pause][serious, composed narrative tone]そしてその朝、彼女は町からいなくなった。[soft exhalation]鞄ひとつと、<emphasis>書きかけの地図</emphasis>だけを持って。` |
| Talk-show monologue | `[casual, conversational]はい、というわけで今週も始まりました。[soft inhalation]いやあ、急に寒くなりましたね。[breathy chuckle]僕、先週まで半袖で過ごしてたんですけど、さすがに昨日、<emphasis>押し入れの奥から</emphasis>こたつを出しました。[brief pause][thoughtful, conversational]で、こたつって、出した瞬間に生活が変わるじゃないですか。[drawn-out thinking hum]なんていうか、[brief pause]<fast>もう全部こたつの中で済ませたくなる</fast>んですよね。[light chuckle][amused, smiling tone]今日の収録も、実はこたつからお届けしています。` |
| Soft bedtime talk | `<soft>[gentle, breathy]今日は、眠れるまでそばにいますね。[soft inhalation]まずは、肩の力を抜いて。[soft breathy exhale]<slow>吸って……[long pause]吐いて……</slow>[soft breathy sigh]そう、とっても上手です。[pause][tender, breathy]今日あったことは、いったん全部、枕の横に置いておきましょう。[soft inhale]明日の朝、また拾えばいいんですから。[soft breathy giggle]<slow>だんだん、体があたたかくなってきます。</slow>[long pause]おやすみなさい。[soft breathy exhalation]</soft>` |
| A monologue whose emotion keeps changing | `[cheerful and animated]ねえ聞いて、今日ね、帰り道で<emphasis>すっごく</emphasis>大きな虹を見たの![quick breath]写真撮ろうと思ったんだけど、[flustered, stammering]あ、あれ、スマホ、どこだっけ……[sharp gasp][panicked, breathless]<fast>うそ、ない、ないない!</fast>[shaky inhale][tearful, trembling]どうしよう、あの中に、おばあちゃんとの写真、全部入ってるのに……[sniffle][pause][hesitant]……え?[brief pause]ポケットの、中?[long breathy exhale][flustered and defensive]し、知ってたし!ちょっと確かめただけだもん!` |
| Narration alternating with quoted lines | `[calm, measured narration]老人は、火のそばに腰を下ろすと、ゆっくりと語りはじめた。[pause][weary, breathy]「わしが若いころ、この森には、<emphasis>声を盗む鳥</emphasis>がおってな」[pause][calm, measured narration]子どもたちは顔を見合わせた。[brief pause][curious]「声を盗まれたら、どうなるの?」[pause][serious, hushed tone]<slow>「二度と、自分の名前を呼べなくなる」</slow>[long pause][calm, measured narration]薪がはぜる音だけが、しばらく部屋に残った。[soft exhalation]その夜、誰も、口笛を吹こうとはしなかった。` |
