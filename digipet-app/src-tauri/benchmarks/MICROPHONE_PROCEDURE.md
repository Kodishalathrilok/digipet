# Real microphone benchmark — procedure

The synthesized-speech benchmark already measures the pipeline on a clean
channel. This measures the channel that actually ships: your voice, your room,
your microphone array.

**It uses the same 32 commands** as the synthesized run, from
`voice_commands.json`. That is the point — the difference between the two runs
is the microphone and the room, nothing else. Do not edit the command list to
make a run easier.

## Before you start

```bash
cd digipet-app/src-tauri
cargo test --lib -- --ignored --nocapture manual_microphone_levels
```

Speak during the three-second window. The last line must say **`GOOD`**. If it
says `FAR TOO QUIET`, stop and fix the input level in
**Settings → System → Sound → Input** — a run at −60 dBFS measures the room, not
the pipeline, and Whisper will invent fluent sentences from the noise.

Confirm the engine as well:

```bash
cargo test --lib -- --ignored --nocapture manual_push_to_talk
```

The header must read `provider : whisper  model: tiny.en`. If it says `sapi`,
the speech model is missing and the run would measure the fallback engine.

## The run

```bash
cargo test --lib -- --ignored --nocapture bench_voice_microphone
```

Thirty-two commands, about six minutes. For each one:

1. The command is printed: `[S01]  say:  "fetch my resume"`
2. Wait for **`speak now`** — the microphone takes roughly half a second to
   open, and anything said before that is lost
3. Say the phrase exactly as printed, then stop talking
4. The transcript, parsed query and selected file are printed immediately

Shorter run while you are getting the hang of it:

```bash
$env:DIGIPET_BENCH_COMMANDS = "8"; cargo test --lib -- --ignored --nocapture bench_voice_microphone
```

A longer window if four seconds feels rushed:

```bash
$env:DIGIPET_LISTEN_SECS = "6"
```

Clear both afterwards, or every later run inherits them:

```bash
Remove-Item Env:DIGIPET_BENCH_COMMANDS, Env:DIGIPET_LISTEN_SECS -ErrorAction SilentlyContinue
```

## What is recorded

Every field lands in `benchmarks/voice_results_microphone.json`, which is
gitignored — results are machine- and run-specific, and a stale one committed
would read as current.

| Field | Meaning |
|---|---|
| `id` | Test ID, e.g. `S01` |
| `intended_text` | The phrase you were asked to say |
| `whisper_transcript` | What the recogniser produced, verbatim |
| `transcript_correct` | Did every content word survive? Punctuation and case are ignored |
| `normalized_command` | The query the command layer extracted |
| `expected_file` | The file the command should reach |
| `selected_file` | The file it actually reached, or null |
| `outcome` | Delivered, asked, or the message given |
| `failure_stage` | Where it went wrong, or null if it succeeded |
| `inference_ms` | Transcription time |

## How failures are attributed

The classification is made from evidence, in this order. **A failure is not
blamed on Whisper merely because it arrived through a microphone.**

| Stage | Assigned when |
|---|---|
| `AUDIO_CAPTURE` | No samples, or an empty transcript |
| `SPEECH_RECOGNITION` | A content word of the intended phrase is missing from the transcript |
| `COMMAND_PARSING` | Every word survived, but the extracted query is empty |
| `AMBIGUITY_HANDLING` | Query correct, candidates found, but it asked instead of choosing |
| `RANKING` | Query correct, the right file was found but a different one won |
| `FILE_SEARCH` | Query correct, the right file was not among the candidates |
| `AGENT_DECISION`, `ROUTING`, `DELIVERY` | Reserved; none observed to date |

The order matters: a wrong transcript is attributed to recognition even when
the parser then behaves oddly, because the parser never had a fair input.

## Reading the result

Compare against the synthesized run in `voice_results_tts.json`. On clean
audio the pipeline currently reaches **31 of 32**, with the single failure a
genuine mis-hearing (`changelog` heard as `changelig`). So:

- **A microphone failure with `transcript_correct: true`** is *not* a speech
  problem. Something downstream lost it, and the stage will say which.
- **A microphone failure with `transcript_correct: false`** is the channel:
  the room, the array, or the speaker. That is the gap between the two runs,
  and it is the number worth knowing before anyone replaces Whisper.

## What not to do yet

Do not change the audio pipeline or the speech model based on a hunch about
this run. Measure first. Three separate attempts to fix voice by adjusting
capture and decoding produced no measurable gain; the two changes that did
help — a parser fix and a scoring fix — were both found by measurement and
were both downstream of Whisper.

---

# First measured run

32 commands, one speaker, laptop microphone array, input level verified `GOOD`
at −22 dBFS beforehand.

```
Exact transcripts        7/32   21.9%      (synthesized: 30/32, 93.8%)
Correct file retrieved  10/32   31.2%      (synthesized: 31/32, 96.9%)
Failure stage           SPEECH_RECOGNITION, 22 of 22
```

## The verb is the problem, not the filename

Splitting the same run by the command verb spoken:

| Verb | Retrieved | Rate |
|---|---|---|
| `fetch` | 1/16 | **6.2%** |
| `get` | 9/13 | **69.2%** |
| `find` | 0/3 | 0.0% |

`fetch` is not being misheard as another word so much as dissolved into the
carrier phrase. Across the run it came back as *"thanks"*, *"that's"*,
*"it's"*, *"such that"*, and once as *"Thanks for watching guys!"*. `get` is a
harder onset and survives.

This **inverts** the hypothesis carried from earlier debugging. That claim was
"the verb survives and the object is lost". The measurement says the opposite:
the verb was lost in 18 of 32 commands, and in five of those the object came
through perfectly.

```
said  "fetch my shopping list"    heard "Thanks for my shopping list."
said  "fetch the demo video"      heard "That's the demo video."
said  "fetch the recipe book"     heard "That's the recipe book."
said  "fetch the book review"     heard "Thanks for the book review."
said  "get the research summary"  heard "at the research summary."
```

Each of those names its file correctly and fails only because no command verb
survived. The command layer refuses them, which is correct -- a transcript
with no verb is not an instruction, and the alternative is the subtractive
parsing that once turned "that's kind of funny" into a search.

**Practical consequence: prefer `get` over `fetch` when speaking.** It costs
nothing and is worth roughly eleven times the success rate on this voice.

## The limit of the ambiguity guarantee

One command selected a file that was not the one asked for:

```
said   "find my bibliography"
heard  "Find my video, Crafty."
chose  Demo_Video.mp4        (wanted Bibliography.txt)
```

Nothing malfunctioned. "Find my video" is an unambiguous request for the
video, so the search was confident and the ambiguity guard had no reason to
fire. That guard protects against a search with no clear winner; it cannot
protect against a *confidently misheard command*, because such a command is
indistinguishable from a correct one about a different file.

So the wrong-delivery rate is **0% on typed input and 1 in 32 on live voice**,
and the second number is a property of speech recognition rather than of the
retrieval design. Any claim about wrong deliveries has to say which channel it
refers to.

---

# Headset run — isolating the microphone

The laptop run and the synthesized run differ by 66 points of retrieval. Two
explanations fit that gap equally well so far, and they lead to opposite
decisions:

- the **microphone and room** are the problem, and the software is fine
- **Whisper** cannot handle this speaker, and better audio will not save it

A headset separates them, because it changes only the first. Same 32 commands,
same order, same pipeline, same expectations — nothing else moves.

One detail worth carrying in: on synthesized audio `fetch` scores **15/16**.
So `fetch` is not a word Whisper struggles with in general; it collapses on
*this* microphone. If the headset restores it, the verb finding was a symptom
of the channel rather than a property of the vocabulary.

## Run it

Plug in the headset and set it as the default input in
**Settings → System → Sound → Input**. Then confirm the level, because a
headset placed badly can be *worse* than an array:

```bash
cd digipet-app/src-tauri
cargo test --lib -- --ignored --nocapture manual_microphone_levels
```

Must read `GOOD`. Then label the run so it cannot overwrite the laptop
baseline:

```bash
$env:DIGIPET_BENCH_LABEL = "microphone_headset"
cargo test --lib -- --ignored --nocapture bench_voice_microphone
```

Say each phrase exactly as printed — **including "fetch" where it says
"fetch"**. Substituting "get" would measure a different thing and destroy the
comparison. Wait for `speak now` each time.

Afterwards:

```bash
Remove-Item Env:DIGIPET_BENCH_LABEL
cargo test --lib -- --ignored --nocapture bench_voice_compare
```

That prints all three channels side by side, the per-verb rates, and every
command that reached a file nobody asked for.

## Reading it

| Result | Reading | What follows |
|---|---|---|
| Retrieval near 90%, `fetch` recovers | The array and the room were the problem | Software is sound; document the headset, stop tuning voice |
| Retrieval 50–70% | Better, still not good | Look at audio preprocessing and decoding, with a real baseline to measure against |
| Retrieval near 30%, `fetch` still fails | The channel was not the cause | First real evidence for evaluating another engine — and only then |

Watch the **wrong file selected** count as separately from retrieval. The
laptop run had one: "find my bibliography" heard as "Find my video, Crafty",
which confidently selected the video. Fewer transcription errors should mean
fewer of those, but the guard cannot catch them by design, so the count is
worth reading on its own rather than folded into a success rate.

---

# Headset run — result

The headset did not fix it.

```
                     Synthetic     Laptop mic      Headset
exact transcript      93.8%          21.9%          28.1%
correct retrieval     96.9%          31.2%          31.2%
wrong file            0/32           1/32           2/32

fetch                 15/16 93.8%    1/16  6.2%     1/16  6.2%
get                   13/13  100%    9/13 69.2%     7/13 53.8%
find                   3/3   100%    0/3   0.0%     2/3  66.7%
```

Retrieval is **identical** on the two microphones, to the command. Transcript
quality rose slightly, 21.9% to 28.1%, and none of it reached the files.

`fetch` is the clearest signal in the whole exercise: **1 of 16 on both
microphones, 15 of 16 on synthesized speech.** A better microphone changed it
not at all. Consistently heard as *"That's"*, *"Catch"*, *"Thanks"*, *"such"*,
*"fix"*.

The variable that survived isolation is therefore **the speaker**, not the
microphone and not the room. Two different capture chains, same result; one
synthetic voice, a completely different result.

## The second wrong delivery is a different defect

The laptop run's wrong delivery repeated exactly, and a new one appeared that
is worse:

```
said   "get the insurance policy"
heard  "Get team students and we'll see."
chose  Portfolio_Web.pdf        (wanted Insurance_Policy.pdf)
```

The transcript is noise. It still delivered, confidently, because the token
`we` prefix-matches `web`:

```
Portfolio_Web.pdf   0.430   ["partial_token_match_1_of_5", "recent"]
candidates: 1     ambiguous: false     -> delivered
```

**The ambiguity guard compares the top two scores. It has nothing to say about
a top score that is simply bad**, and a garbage transcript usually produces one
weak match rather than two competing ones. That is a distinct hole from the
misheard-but-plausible command in `S10`, and it is the one that can be closed
in code.

A floor is measurable but tight. Across the 110-case benchmark the weakest
*correct* delivery scores 0.467, against 0.430 for this one — 0.037 of
headroom, the same knife-edge that made the tier values fragile. The sturdier
signal is the match reason rather than the score: one query token in five
matched anything at all. A **coverage** floor ("deliver only if a real share of
the query matched") separates 20% from 100% instead of 0.430 from 0.467.

Not implemented here. This run was measurement, and a floor deserves its own
measured pass over the corpus before it ships.
