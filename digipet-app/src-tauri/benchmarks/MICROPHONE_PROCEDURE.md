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
