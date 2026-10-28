# Invalidated benchmark runs

## `intent_results_INVALID_cloud_gemini-3_8-flash.json`

**Not a measurement of that model.** 56 of its 62 cases are HTTP 429 and 503 --
quota rejections and overloads -- recorded in `parsed_ok: false`, the same field
a genuinely malformed reply sets. Read as a result it says `gemini-3.8-flash`
produced valid JSON 9.7% of the time, which would rank it below `gemma3:1b` at
37.1%. The model answered 6 questions and was never asked the other 56.

The name keeps the `intent_results_*.json` prefix deliberately, so `.gitignore`
still covers it -- results are not committed. An earlier `INVALID_` prefix read
more clearly in a listing and slipped straight past that rule.

Kept on disk rather than deleted because the run is the evidence for the
harness fix:

- `AgentError::Unreachable` now exists, and both providers use it for a
  transport failure instead of folding it into `BadOutput`. The two mean
  opposite things about a model -- one is evidence about a model that answered,
  the other is the absence of evidence.
- `IntentResult::not_answered` records it per case. Those rows are excluded from
  every rate, and `report` refuses to print a headline when any are present.
- `bench_intent_cloud` asserts that *no* case went unanswered. The previous
  assertion only required that one case got through, which this run satisfied.

To re-run it, pace the requests under the per-minute quota:

```
$env:GEMINI_API_KEY = "<your key>"
$env:DIGIPET_CLOUD_MODEL = "gemini-3.8-flash"
$env:DIGIPET_BENCH_PACE_MS = "4000"
cargo test --lib bench::intent::bench_intent_cloud -- --ignored --nocapture
```
