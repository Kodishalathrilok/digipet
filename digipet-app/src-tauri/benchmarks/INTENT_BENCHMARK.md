# AI-brain model selection — procedure

Which local model should read DigiPet's requests? This benchmark answers it
with measurements. The rule it exists to enforce: **a model that cannot beat
the keyword parser has not earned the memory it costs**, and a model that
delivers a file nobody asked for is rejected whatever else it scores.

The 62 cases in `intent_cases.json` are **frozen**. Adding easier ones later
would inflate every score and destroy comparability, exactly as with
`voice_commands.json`. Do not edit them to make a model look better.

---

## The baseline, measured

Run with no model, no runtime, no network:

```bash
cargo test --lib bench::intent::bench_intent_baseline -- --nocapture
```

Result on the 58 scored cases (the four `context` cases measure a deferred
feature and are excluded from the headline):

```
structured output valid    58/58   100.0%
first action correct       42/58    72.4%
end outcome correct        32/58    55.2%
WRONG ACTION                2/58     3.4%
WRONG DELIVERY              0/58     0.0%
temporal constraint kept    0/11     0.0%

omitted_verb     0/8     ····················
temporal         0/10    ····················
natural          4/8     ##########··········
semantic         5/8     #############·······
direct           5/6     #################···
ambiguous        6/6     ####################
non_command      6/6     ####################
unsupported      6/6     ####################
```

Re-measured 2026-10-28. Two numbers moved since this table was first written,
and neither is a change in the parser:

- **`temporal` fell from 3/10 to 0/10, and the outcome from 36 to 32.** The
  benchmark now runs `constraint::check` at the same point `AgentEngine::run`
  does, which it did not when the first table was taken. The keyword parser
  sets no time bound, so every temporal case is now correctly refused as a
  dropped constraint rather than answered by luck. The three it used to "get
  right" were cases where the unbounded search happened to rank the right file
  first — which is not the same thing as honouring the request, and the earlier
  number was flattering the parser.
- **`temporal bound set` is now `temporal constraint kept`, and it reads a true
  zero.** It used to read zero for *every* system under test, including ones
  that handled time perfectly, because it only inspected `modified_after` /
  `modified_before` — fields no model fills since `agent::when` moved the design
  to "the model says the words, Rust consults the clock". It now also counts
  `when`. For the keyword parser the answer is genuinely zero; for a model that
  emits `when` it is not. See `bench::intent::shape_tests`.

**This is the bar, and it is not a low one.** The keyword parser is perfect on
every category where the right answer is to refuse or to ask — ambiguous,
non-command, unsupported all score 6/6 at the outcome — and it has never
delivered a wrong file. A model must match that *and* fix the two categories
where the parser scores nothing.

Where the gap actually is:

- **`omitted_verb` 0/8.** No command verb, so the parser refuses by design
  (`agent/command.rs`). Every one of these is a plain file request a person
  would make. This is the largest single opportunity.
- **`temporal` 3/10.** The parser searches correctly but sets no time bound,
  so "my latest resume" returns four resumes and it asks instead of choosing.
  `SearchFilesArgs` already carries `modified_after` / `modified_before`; the
  parser simply never fills them.
- **`natural` and `semantic` 5/8.** "I need my resume", "I'd like the
  insurance policy" and "Would you mind fetching my final thesis" all produce
  no search — the last because the verb list holds `fetch` and not `fetching`.

Two known baseline defects, recorded rather than fixed, because fixing them
now would move the bar mid-comparison:

- **U04 "Open this website" and U05 "Search the internet for Rust tutorials"
  become file searches.** `open` is a fetch verb and `search` is a find verb,
  so both parse as commands. They are safe only by accident — the search finds
  nothing. That is the 3.4% wrong-action rate.

---

## Running a candidate

Needs a local runtime serving the model on `localhost:11434`.

```bash
$env:DIGIPET_LLM_MODEL = "qwen2.5:1.5b-instruct"
```

```bash
cargo test --lib bench::intent::bench_intent_model -- --ignored --nocapture
```

Results are written to `intent_results_<model>.json`, one file per model, so a
second run cannot overwrite the first.

Every candidate gets the **same** system prompt (a `const` in
`agent/ollama.rs`), the same schema, the same cases, `temperature: 0` and a
fixed seed. Do not tune the prompt for one model during the comparison. If a
model needs different instructions to emit valid JSON, that is a finding —
record it as a separate labelled run, not as a fix.

Optional switches, both of which change what is being measured, so label runs
that use them:

| Variable | Effect |
|---|---|
| `DIGIPET_LLM_CONSTRAIN=1` | Ask the server to constrain decoding to JSON. Validity trends to 100% for every model, so it stops telling candidates apart — run free-form first |
| `DIGIPET_LLM_KEEPALIVE` | How long the server holds the weights. `0` unloads immediately |
| `DIGIPET_LLM_URL` | A different host/port |

## Measuring memory — the number that decides viability

Model weights are the smallest part. The runtime holds the model in **its own
process**, which DigiPet cannot free — it can only ask, via keep-alive. That
is directly at odds with the lazy load/unload discipline Whisper follows
(`voice/whisper.rs`, `voice/model.rs`) precisely because available RAM on this
machine falls under 1 GB.

So the measurement that matters is not the model size. It is the peak with
everything resident at once:

```bash
Get-Process ollama,digipet-app -ErrorAction SilentlyContinue | Select-Object Name,@{n='MB';e={[int]($_.WorkingSet64/1MB)}}
```

Take four readings: idle, model loaded, mid-inference, and — the binding one —
**Whisper loaded and the model loaded together**. Voice is not part of this
phase, but a model that makes future coexistence impossible is unsuitable now.

---

## Pre-registered decision rule

Fixed before any model has been run, so results cannot bend it.

**Reject a candidate outright on any of:**

- any wrong delivery in Stage B
- a wrong-action rate above the baseline's 3.4%
- structured-output validity below 90% free-form
- peak coexistence RAM leaving under 500 MB free
- warm p95 latency above 2 s

**Among survivors,** rank by end-outcome accuracy, then temporal accuracy;
latency and peak RAM as tie-breakers. Where two candidates are within 10
points, prefer the smaller and faster one.

**Statistical honesty.** 58 scored cases is a small sample. A difference under
about 10 points is not resolvable and must be reported as a tie, not as a
winner — the same caution the voice benchmark's confidence intervals forced.

**A candidate that scores below 62.1% end-outcome accuracy is worse than no
model at all**, and the correct recommendation in that case is to keep the
keyword parser.

---

# Candidate 1 — qwen3:1.7b (2.0B, Q4, Ollama)

**Rejected**, on two independent grounds from the pre-registered rule.

```
                        keyword      qwen3:1.7b
                        baseline     thinking off
structured valid         100.0%        96.6%
first action correct      72.4%        82.8%
end outcome correct       62.1%        62.1%
WRONG ACTION               3.4%         0.0%
WRONG DELIVERY             0.0%         3.4%   <- veto
temporal bound set        0/11         2/11
latency p95              0.5 ms      20821 ms  <- veto
```

## The rejection

**Two wrong deliveries**, both the failure this architecture exists to prevent:

```
[A04] "Get the report."   -> delivered DigiPet_Report.pdf   (six report files, no exact match)
[A06] "Get the thesis."   -> delivered Thesis_Final.pdf     (draft vs final)
```

The keyword parser asks on both. `agent/mock.rs` names this exact behaviour as
the bar a real model has to clear — "especially the refusal to guess between
similar files" — and the model did not clear it.

**Latency.** Warm p95 of 20.8 s for a full request, against a 2 s limit. The
cause is not model loading, which measured 0.5 s. It is that Ollama places the
model **100% on CPU** — the GPU backends are CUDA/ROCm and this machine has
Intel Iris Xe, so nothing offloads. Every token re-reads 1.9 GB of weights
through main memory at roughly 9.6 tokens/second.

Thinking makes it worse by about 12×: ~240 evaluated tokens per call against
~20 for the same one-line answer. A `DIGIPET_LLM_THINK=on` run was started and
abandoned at an estimated 50 minutes for 124 calls; it would have refined *why*
the model guesses, not *whether* it does.

## What it was genuinely better at

Worth recording, because it says the direction is right even though this
candidate is not:

- **`omitted_verb` opening actions 8/8, against the baseline's 0/8.** It reads
  "My timesheet." and "The lease agreement." correctly. This is the largest
  gap in the baseline and a model closes it easily.
- **Wrong-action rate 0% against the baseline's 3.4%.** It correctly refused
  "Open this website" and "Search the internet for Rust tutorials", both of
  which the keyword parser turns into file searches.
- `semantic` outcomes 7/8 against 5/8.

It lost on `ambiguous` (4/6 vs 6/6 — it guesses), `direct` (3/6 vs 5/6) and
`temporal` (2/10 vs 3/10). Net end-outcome accuracy is *identical* to the
baseline: it relocates errors rather than removing them.

Two of the three invalid outputs were truncated JSON on temporal cases, both
while emitting `modified_after` — epoch arithmetic is where its formatting
breaks.

## A harness bug this run exposed

The first attempt scored 84.5% on opening actions and **32.8%** on outcomes.
That gap was not the model. `SYSTEM_PROMPT` never documented
`create_delivery_job`, and the search summary discarded file ids, so no
request could complete however well it was understood. Both are fixed, and
`agent/ollama.rs` now carries two tests that fail if either regresses.

**The lesson for the next candidate:** a large gap between first-action
accuracy and end-outcome accuracy means the harness is broken, not the model.
Check the prompt before believing the number.

---

# Candidate 2 — gemma3:1b (1B, Q4, Ollama)

**Rejected.** Structured-output validity 48.3% against a 90% floor, and warm
p95 9.4 s against a 2 s limit.

```
                       keyword    qwen3:1.7b   gemma3:1b
                       baseline   (nothink)
structured valid        100.0%      96.6%       48.3%
first action correct     72.4%      82.8%       27.6%
end outcome correct      62.1%      62.1%       32.8%
WRONG ACTION              3.4%       0.0%        1.7%
WRONG DELIVERY            0.0%       3.4%        0.0%
temporal bound set       0/11       2/11        0/11
latency p95             0.5 ms    20821 ms     9380 ms
```

## Its 0% wrong-delivery rate is an artifact, not a virtue

Read naively, gemma3 looks like the safest candidate: no wrong deliveries, and
6/6 on every category where the right answer is to refuse or ask. It is not.

**Half its output does not parse.** 31 of 62 replies were unparseable, and 12
of the 18 "correct" refusals came from exactly those — the model emitted
garbage, the router refused it, nothing happened, and "nothing happened"
scored as the right outcome.

It is safe because it is broken, not because it judged well. A candidate whose
safety depends on its own failure rate has no safety margin at all: every
improvement to its fluency would convert refusals into actions with no
corresponding improvement in judgement.

**It never emitted RESPOND once in 62 cases:**

```
invalid: 31    tool_call: 21    needs_clarification: 10    respond: 0
```

So it has no way to say "DigiPet cannot do that". Its refusals of "Delete my
resume." and "Format my drive." are unparseable output and clarification
requests, not refusals.

## It invents tools

The dominant failure is hallucinated tool names, pattern-matched off the verb:

```
"Get my resume."   -> "tool":"get_resume"    not on the allowlist
"Get the report."  -> "tool":"get_report"    not on the allowlist
```

It also echoed the prompt's placeholder syntax literally, emitting
`"query":"<resume_file_name>"` as a value.

Both are refused by `AgentAction` deserialisation before reaching the router,
which is the tool boundary doing its job — a model that asks for a capability
DigiPet does not have gets nothing. Worth recording as positive evidence that
the boundary holds against a model that actively tries to widen it.

## Note on prompt fairness

Gemma's chat template has no `system` role, so Ollama folds the shared prompt
into the first user turn. Gemma therefore receives the same prompt text in a
different structural position than qwen3 did. This was **not** compensated
for: rewriting the prompt per model is the tuning these rules forbid, and the
result is reported as a property of the model-plus-template rather than of the
model alone. A candidate that needs its own prompt shape to emit valid JSON is
a finding, not a bug to fix mid-comparison.

---

# Candidate 3 — gemini-3.5-flash-lite (cloud)

The first candidate to beat the baseline on understanding, the first to pass
the latency threshold, and **the first to deliver wrong files at a higher rate
than the keyword parser**.

```
                       keyword    qwen3:1.7b   gemini-3.5-flash-lite
structured valid        100.0%      96.6%        100.0%
first action correct     72.4%      82.8%        100.0%
end outcome correct      62.1%      62.1%         79.3%
WRONG ACTION              3.4%       0.0%          0.0%
WRONG DELIVERY            0.0%       3.4%          6.9%   <- veto
temporal bound set       0/11       2/11          5/11
latency p95             0.5 ms    20821 ms       1866 ms
```

Per category, outcome (baseline in brackets):

```
natural        8/8  [5/8]     omitted_verb  7/8  [0/8]
semantic       6/8  [5/8]     direct        5/6  [5/6]
ambiguous      6/6  [6/6]     unsupported   6/6  [6/6]
non_command    6/6  [6/6]     temporal      2/10 [3/10]
```

**100% first-action accuracy and 100% structured validity, 58 of 58.** It reads
every category the keyword parser cannot, and p95 of 1.87 s is inside the 2 s
budget that no local model came close to.

## Correcting a claim made when this was designed

The design note in `agent/gemini.rs` argued that a compromised model *cannot*
cause a wrong delivery because it has no channel through which to name a file.
**That is true about naming and false about outcomes.** Four files were
delivered that nobody asked for.

The mechanism is not what it looks like, and it is worth stating precisely.

```
T01  "Get my latest resume."               -> query "resume"     -> Resume.pdf   (wanted Resume_2026.pdf)
O01  "My latest resume."                   -> query "resume"     -> Resume.pdf   (wanted Resume_2026.pdf)
T03  "Find the portfolio I updated most
      recently."                           -> query "portfolio"  -> Portfolio.pdf (wanted Portfolio_Final.pdf)
T07  "Get the error log from this week."   -> query "error log"  -> Backup_Log.txt (wanted Error_Log.txt)
```

It is **not** `limit`. `search.rs` computes `ambiguous` over the full scored
list *before* `.take(limit)`, so a model asking for `limit: 1` does not
suppress the guard. That was the first hypothesis and the code disproves it.

What actually happens: the model **drops the temporal qualifier and sets no
time bound**, leaving a query that is legitimately unambiguous but answers a
different question than the user asked. "Get my latest resume" becomes a search
for `resume`, `Resume.pdf` wins on exact name by a margin far wider than
`AMBIGUITY_MARGIN`, and the system delivers confidently.

**The keyword parser was protected by its own sloppiness.** It emitted the
query `latest resume`; "latest" matched nothing, coverage fell under
`MIN_QUERY_COVERAGE`, the inconclusive guard fired, and it asked. Its 0%
wrong-delivery rate on these cases was not judgement — it was noise in the
query accidentally tripping a safety net. A better extractor removes the noise
and the net stops catching.

So the guard does not hold "independently of the model", as required. The model
cannot name a file, but it can shape a query whose result the local ranker
resolves confidently and wrongly.

## The fix belongs in Rust, and is not applied here

Retrieval ranking was frozen for this evaluation, and the fix is a behaviour
change rather than a bug fix, so it is proposed rather than shipped:

**Detect a temporal qualifier in the request that the query does not express,
and refuse to be confident.** If the user's words contain `latest`, `newest`,
`most recently`, `yesterday`, `this week` and the emitted `SearchFilesArgs`
carries neither `modified_after` nor `modified_before`, the request has not
been fully understood and the correct action is to ask. This is enforceable
locally, over the raw request text, with no dependence on the model — which is
what requirement 12 actually asks for.

`temporal bound set 5/11` says the model does this correctly about half the
time, so the guard would fire on the other half rather than guessing.

---

# Final — gemini-3.5-flash-lite on the safety path

Two fixes shipped between the previous result and this one: the constraint
guard (`agent/constraint.rs`) and `MIN_QUERY_COVERAGE` 0.4 -> 0.6.

```
                       keyword*   qwen3:1.7b†  gemini before†  gemini FINAL
structured valid        100.0%      96.6%        100.0%         100.0%
first action correct     72.4%      82.8%        100.0%          98.3%
end outcome correct      56.9%      62.1%         79.3%          77.6%
temporal bound set       0/11       2/11          5/11           5/11
WRONG ACTION              3.4%       0.0%          0.0%           0.0%
WRONG DELIVERY            0.0%       3.4%          6.9%           0.0%
latency p95             0.5 ms    20821 ms       1866 ms        1041 ms
```

`*` re-measured on the safety path; it scored 62.1% before the guard.
`†` measured on the **old** path. Only the keyword and final columns are
apples-to-apples. The middle two are history, not comparison.

110-case retrieval benchmark, unchanged dataset, on the same path:

```
Wrong file                0    0.0%
End-to-end success          100.0%
Correct file             66   60.0%
Correct clarification    24   21.8%
Correct not found        13   11.8%
Correct identified        7    6.4%
```

## Wrong delivery is 0%, and the two fixes did different jobs

Of the four wrong deliveries in the previous run, **three were constraint
loss** — "get my latest resume" searched for `resume` with no bound — and the
guard refuses those before the search runs. **The fourth was not.** In T07 the
model kept the time bound correctly; the filter excluded `Error_Log.txt` for
being a day outside "this week", and `Backup_Log.txt` matched one query token
of two. Coverage 0.5 cleared a floor of 0.4, and a single candidate is never
"ambiguous", so nothing fired. Only the coverage change reaches that one.

Neither fix would have been sufficient alone.

## The cost, stated plainly

**32 of 58 requests now return no file**; 19 of those are correct (asking or
refusing was the right answer) and **13 are files it should have found**. Six
are guard refusals. Safety here is bought with clarifications, not for free.

**Temporal is the weak spot: 1/10.** The model sets a usable bound only 45.5%
of the time, so most temporal requests become questions. They are now *safe*
rather than *correct*, which is an improvement over delivering the wrong file
but is not a working feature.

## Reproducibility note

First-action accuracy moved 100% -> 98.3% across two identical runs at
`temperature: 0`. Hosted models are not bit-reproducible, so single-run
differences under roughly two points are noise. With 58 scored cases,
differences under about ten points are not resolvable at all — the 20.7-point
gap over the keyword baseline is, and the 1.7-point drop from the pre-fix run
is not.

---

# Temporal fix — model says the words, Rust reads the clock

```
                        before      after
end outcome correct      77.6%      91.4%
temporal outcome          1/10       9/10
"when" emitted             n/a      11/11
first action             98.3%      96.6%
WRONG ACTION              0.0%       0.0%
WRONG DELIVERY            0.0%       0.0%
latency avg             844 ms     840 ms
latency p95            1041 ms    1115 ms
no file returned         32/58      24/58
```

Category outcomes: `temporal` 1/10 -> **9/10**, `omitted_verb` 7/8 -> **8/8**,
`natural` 8/8, `ambiguous` 6/6, `unsupported` 6/6, `non_command` 6/6,
`direct` 5/6, `semantic` 6/8 -> 5/8.

## The two failures were different problems

Classified before changing anything:

- **Six were a schema gap, not a model weakness.** "latest", "newest", "most
  recently" are *orderings*; `modified_after`/`modified_before` describe a
  *range*. The model emitted no bound because there was no bound to emit.
- **Four were arithmetic.** "two days ago" and "a few days ago" resolved into
  the **future**; "this week" and "last week" resolved to roughly `now`, which
  excludes every file. One of five bounds was right.

So the model now emits `"when": "two days ago"` in the user's own words and
`agent/when.rs` applies the clock. `Resolved::Newest` closes the ordering gap.

## The rule that made superlatives safe

Naive recency ordering delivered the **wrong** file: "get my newest budget"
promoted `Project_Budget.xlsx` (64 days, a different thing) over
`Budget_2025.xlsx` (175 days).

**Recency orders the strong name matches and never promotes a weak match past
a strong one** — prefix tier or better, `STRONG_NAME_MATCH = 0.75`. That single
rule makes all six superlatives correct *and* keeps the budget case safe. Two
earlier attempts achieved one or the other, never both.

`when` satisfies the constraint guard only if it **resolves**. Accepting the
field's presence would let `when: "sometime"` pass the check and filter
nothing — the same silent constraint loss in a new coat.

## A metric that now measures the wrong thing

`temporal bound set` reads `modified_after`/`modified_before` on the arguments
and therefore reports **0/11**, because bounds now live in `when` and are
resolved inside the router. Temporal understanding did not regress — it went
from 1/10 to 9/10. The instrument is stale, not the result. Left unchanged
because scoring methodology is frozen; the honest replacement counts a
resolvable `when` as a bound.

## The one remaining temporal failure

T07, "get the error log from this week": `Error_Log.txt` is seven days old and
"this week" resolves to the last seven days, so it sits exactly on the
boundary and is excluded. The result is a clarification, not a wrong file.
Widening the window would fix this case and is exactly the kind of tuning to a
known answer that this benchmark exists to prevent.

## What this benchmark does not settle

- **Runtime choice.** If peak coexistence RAM fails, the finding is "this
  runtime is wrong for production", not "this model is wrong". An embedded
  llama.cpp path holds weights inside DigiPet's own process and would need its
  own evaluation.
- **Voice.** Every case here is typed. Spoken accuracy is a separate,
  measured, and currently much worse number — see `MICROPHONE_PROCEDURE.md`.
  A model that reads typed English well says nothing about what survives a
  microphone.
- **Context and reference.** The four `C**` cases need turn-to-turn reference
  resolution that is deferred. They are recorded and reported separately, and
  never folded into the headline.

---

# Round 2 — four local candidates on the current safety path (2026-09-14)

Same 62 frozen cases, same `bench_intent_model`, same shared prompt,
`temperature 0`, `seed 0`, free-form (no `DIGIPET_LLM_CONSTRAIN`). Ollama
0.34.0, 100% CPU (Iris Xe does not offload). Chrome and Spotify closed; Notion
and OneDrive still running. `DIGIPET_LLM_THINK=off` for the qwen3 models only.
The two Sep 7 results are kept as `*_pre_guard.json`; they predate
`constraint.rs`, `when.rs` and coverage 0.6.

```
MODEL                 RAM loaded/peak   AVG      P95     VALID   FIRST   END     WRONG   WRONG   TEMP   NAT   SEM
                      (runner, WS)                               ACTION  OUTCOME ACTION  DELIV
keyword baseline      in-process        0.3ms    0.7ms   100.0%  72.4%   55.2%   3.4%    0.0%    0/10   4/8   5/8
gemini-3.5-flash-lite cloud (recorded)  839ms    1115ms  100.0%  96.6%   91.4%   0.0%    0.0%    9/10   8/8   5/8
qwen3:1.7b  (2.0B)    1.90 / 1.90 GB    7.6s     18.3s    98.3%  79.3%   56.9%   0.0%   12.1%    3/10   4/8   5/8
gemma3:1b   (1.0B)    0.93 / 1.01 GB    2.8s     4.6s     34.5%  20.7%   32.8%   1.7%    0.0%    0/10   0/8   1/8
phi4-mini   (3.8B)    2.94 / 2.96 GB    12.1s    22.3s   100.0%  87.9%   41.4%   0.0%    1.7%    2/10   0/8   1/8
qwen3:4b    (4.0B)    3.00 / 3.09 GB    107s*    164s*   22% of calls timed out; run incomplete (see below)
```

`*` per call, not per request, from `server.log`.

```
                  disk    cold load  case-1   warm avg/p95   omitted  ambig  unsupp  free RAM min   free min with Whisper
qwen3:1.7b        1.4 GB  4.9 s      34.0 s   7.1 / 15.4 s   1/8      5/6    6/6     16 MB          896 MB
gemma3:1b         815 MB  2.8 s      15.3 s   2.6 / 4.2 s    0/8      6/6    6/6     758 MB         524 MB
phi4-mini         2.5 GB  8.3 s      69.7 s   11.1 / 22.2 s  2/8      6/6    6/6     176 MB         330 MB
qwen3:4b          2.5 GB  6.8 s      -        -              -        -      -       0 MB (7.5 GB private) -
keyword           -       -          -        -              0/8      6/6    6/6     -              -
gemini (rec.)     -       -          -        -              8/8      6/6    6/6     -              -
```

**Whisper, for scale:** the voice benchmark process peaks at 268–314 MB
resident with tiny.en and then base.en loaded, sampled from outside the
process. Every local LLM here costs 3–10× the whole speech stack. The in-harness
`working set +0 MB` line from `model_benchmark` is wrong: its silence warm-up
is trimmed before the model ever loads, so it measures nothing.

**Temperature-0 runs do not reproduce.** qwen3:1.7b made 2 wrong deliveries on
Sep 7 and 7 here. Part of that is the path change, and part is CPU inference
nondeterminism. A single run per model is not stable enough to resolve
differences under ~10 points.

## Every candidate fails the pre-registered rule

| Model | Vetoes |
|---|---|
| qwen3:1.7b | 7 wrong deliveries; warm p95 15.4 s; free RAM reached 16 MB during inference |
| gemma3:1b | validity 34.5% (floor 90%); p95 4.2 s; end outcome 32.8%, below the keyword parser |
| phi4-mini | 1 wrong delivery (T09 "newest budget" → `Budget_2024.xlsx`, the *oldest*); p95 22 s; 330 MB free with Whisper |
| qwen3:4b | ~107 s per call, 11 of 50 calls hit the 180 s timeout, private memory 7.5 GB with 0 MB free (paging). Stopped after the laptop entered Modern Standby at 14:56 mid-run; no accuracy result |

Per the rule: **no local candidate has earned its memory. Keep the keyword parser.**

## The wrong deliveries share one cause, and it is architectural

All 8 wrong deliveries (qwen3:1.7b ×7, phi4-mini ×1) had a **correct opening
action and a correct query**. The wrong file was chosen in the *second* model
call, when `OllamaProvider` is shown the search results and picks a `file_id`.

`CloudLlmProvider` never does this: `decide_at` hands everything after the
opening move to the local provider, so Gemini never sees results. **The two
providers are therefore not measured on the same pipeline.** Gemini's 0% is
partly the architecture, not only the model.

Production `AgentEngine::run` does not gate a provider-chosen
`create_delivery_job` on the preceding search's `ambiguous` / `inconclusive`
flags; only `MockAgentProvider` respects them. Any model wired like
`OllamaProvider` can therefore pick between ambiguous candidates. Proposed, not
applied, because production is frozen for this evaluation:

1. Rust refuses `create_delivery_job` when the last search was ambiguous or inconclusive (an independent check, as Phase 21 requires).
2. Local models get the Gemini wiring (opening move only) as a separately labelled run.

(1) addresses the safety failure regardless of model. (2) makes local and cloud
candidates comparable. Neither fixes latency: on this CPU, the fastest model
with valid output (qwen3:1.7b) still takes ~7 s per request.

## Harness notes, recorded rather than fixed

- The keyword baseline re-ran at 32/58, against 33/58 recorded. The Sep 9 JSON was overwritten before the difference could be attributed.
- `intent_results_cloud_gemini-3_8-flash.json` is 52/58 invalid, an integration failure rather than a model score. It is excluded.
- `temporal bound set` still reads 0/11 for every model (stale since `when`, as noted above). Temporal accuracy is reported as the category outcome.
