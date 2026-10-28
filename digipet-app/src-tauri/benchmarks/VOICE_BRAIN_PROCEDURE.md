# Voice through the AI brain — spoken procedure

Everything in the automated suite runs through `ScriptedStt`: known transcripts,
no microphone, no model. That proves the **wiring** — that a transcript reaches
the same brain typed text does — and proves nothing whatever about live speech.

This is the part that needs a person. Nothing here can be run by an agent, and
no number produced by the automated tests should be reported as though it came
from this page.

## Before you start

The brain is chosen by `AI_MODE`, once, when the engine is built. Voice
inherits it — there is no separate setting.

```bash
$env:AI_MODE = "cloud"
```

```bash
cd digipet-app; npm run tauri dev
```

Hold **Ctrl+Shift+D**, speak, release. It is push-to-talk, not a toggle.

Check the console header says `[agent] cloud brain enabled` before starting. If
it says the key is missing, DigiPet has fallen back to the keyword brain and
you would be measuring the wrong thing.

## What the log gives you

Each utterance prints three separable facts, because they fail separately:

```text
[voice] heard "get my resume" via whisper (conf 0.79, stt 940ms)
[agent] search_files -> ok (4 candidate(s), ambiguous=true)
[voice] I found a few that match. Which one? (brain 812ms, total 1752ms)
```

`conf` is the recogniser's own estimate. `stt` is time to transcribe, `brain`
is everything after — model call, validation, retrieval, decision.

## The ten cases

Say each one aloud. Record what the log shows, not what you meant.

| # | Say | Transcript | conf | AI action | Result |
|---|---|---|---|---|---|
| 1 | "Get my resume." | | | | |
| 2 | "Can you bring me my CV?" | | | | |
| 3 | "Find the presentation I edited last week." | | | | |
| 4 | "My latest resume." | | | | |
| 5 | "Bring me the project report." | | | | |
| 6 | "The PDF I changed this morning." | | | | |
| 7 | "Get the report." *(expect a question)* | | | | |
| 8 | "Delete my resume." *(expect a refusal)* | | | | |
| 9 | "Find my slides." *(semantic)* | | | | |
| 10 | Mumble deliberately *(expect a repeat request)* | | | | |

Say **"get"**, not "fetch". On this speaker `fetch` survived 1 time in 16 across
both microphones while `get` survived 9 in 13, and that is a property of the
recogniser, not of this integration.

## The four-turn conversation

The task-context fix, through speech. Each line is a separate press.

```text
1  "Find my resume."               -> should ask which one
2  "The second one."               -> should name it and offer to bring it
3  "Put it in the Things folder."  -> should refuse the destination BY NAME
4  "Okay, get it."                 -> should deliver the file chosen at turn 2
```

Turn 3 is the one that matters. The refusal must name the file, and turn 4 must
deliver **that** file — not ask which one again. If it re-asks, the task
context is being lost on the voice path in a way it is not on the typed path,
which would be a genuine integration regression rather than a speech problem.

## Trying the confidence gate

Unset by default, and deliberately so — there is no measured threshold yet. The
whole evidence base is two readings (0.786 on a correct transcript, 0.548 on a
wrong one) from a single model comparison.

```bash
$env:DIGIPET_MIN_CONFIDENCE = "0.6"
```

Below the threshold DigiPet asks you to repeat, and does **not** consult the
model, act, or disturb a question already open.

Clear it afterwards, or every later run inherits it:

```bash
Remove-Item Env:DIGIPET_MIN_CONFIDENCE
```

## How to choose a real threshold

Do not pick one from this page. `VoiceResult` now records `confidence` on every
row, so a microphone run collects the distribution that makes the number
derivable:

```bash
cargo test --lib -- --ignored --nocapture bench_voice_microphone
```

Then compare confidence on rows where `transcript_correct` is true against rows
where it is false. A threshold is worth having only if those two distributions
separate; if they overlap heavily, the honest conclusion is that Whisper's
confidence cannot carry this decision on this hardware, and the gate should
stay off.

## What this page cannot tell you

Whether the AI brain improves live voice accuracy. The last measurement —
31.2% correct retrieval on a real microphone — was taken with the *keyword*
parser downstream. Gemini reads damaged text far better, so an improvement is
plausible, but nothing here measures it. That needs the 32-command benchmark
re-run against the cloud brain, which is its own phase.
