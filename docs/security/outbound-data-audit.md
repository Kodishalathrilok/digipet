# Outbound data audit

What DigiPet can send off this computer, established from the source rather
than from the README. Maintain this file whenever a network-capable code path
is added, removed or changed.

- **Audited:** 2026-10-28, branch `benchmark-harness-fixes` on top of `9d3881a`, plus the uncommitted working tree as it stood that day.
- **Method:** grep of every Rust source file for HTTP clients and socket primitives (`ureq`, `reqwest`, `hyper`, `TcpStream`, `UdpSocket`, `std::net`, `WebSocket`) and for literal URLs; the same for `index.html` and `src/main.ts`; `cargo tree -i` for network crates in the dependency graph; reading `tauri.conf.json` and `capabilities/default.json`; reading the ureq 3.4.0 source for the headers and environment behaviour it adds on its own.
- **Not covered:** traffic from Windows, the WebView2 runtime or other software on the machine. Nothing here was captured on the wire.

## Summary

| # | Destination | Purpose | Default | Data sent | Evidence | Risk | Action |
|---|---|---|---|---|---|---|---|
| 1 | `fonts.googleapis.com`, `fonts.gstatic.com` | Quicksand web font for the panel UI | **On, every window load** | IP, user agent, origin, timing. No user content. | `index.html` lines 7–11 (working tree) | **High.** A launch ping to Google in an app documented as "nothing leaves the machine". | Bundle the font or use a system stack; add a CSP. |
| 2 | `generativelanguage.googleapis.com` | Cloud intent interpretation (Gemini) | Off. Needs `AI_MODE=cloud` and `GEMINI_API_KEY`. | The user's request text (typed **or transcribed speech**), the current epoch time, a static system prompt, the API key in a header | `gemini.rs::build_payload`; `gemini_tests.rs` exact-payload tests; `isolation_tests.rs` | Medium when enabled. Request text leaves the machine. | Keep as an explicit benchmark baseline only. Never the default. |
| 3 | `huggingface.co`, plus redirect targets | One-time Whisper model download | Off until the user presses Download | Nothing user-derived. IP, user agent, which model was chosen. | `voice/model.rs::download`, `KNOWN_MODELS` | Low for privacy. Supply chain: no pinned hash. | Pin SHA-256 digests once verified against the real files. |
| 4 | `localhost:11434` or `DIGIPET_LLM_URL` | Local model via Ollama | Not reachable from the product; `#[ignore]`d benchmark only | Benchmark case text, clock, static prompt | `ollama.rs::body`; `the_body_carries_the_request_and_nothing_else` | Low. Plain HTTP if pointed at a remote host. | Reject non-loopback URLs, or document that it must stay loopback. |
| 5 | `localhost:1420` | Vite dev server | Debug builds only | Asset requests | `tauri.conf.json` `build.devUrl` | None (loopback, development) | — |

Paths established as **not** present:

- **Telemetry, crash reporting, analytics, update checks.** None. No updater plugin is registered, `bundle.createUpdaterArtifacts` is unset, and no telemetry crate is in the dependency graph.
- **WebSockets and raw sockets.** None in DigiPet's own source.
- **`reqwest` / `hyper`.** In `Cargo.lock` only as tauri dependencies for non-Windows targets. `cargo tree -i reqwest` for the host target prints nothing, so they are not compiled into the Windows build.
- **Audio, file contents, filenames, paths, file ids and candidate lists.** None of these reach any network call in DigiPet's own code. Details under each path below.

## 1. Google Fonts — verified, default on

`digipet-app/index.html` (uncommitted working tree; not in any commit up to `9d3881a`):

```html
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=Quicksand:wght@500;600;700&display=swap" ... />
```

Both windows defined in `tauri.conf.json` (`panel` and `tag`) load `index.html`, so the stylesheet is requested whenever either window loads. Browser caching may cut repeat fetches, but the first one happens on every launch. Google receives the machine's IP address, the WebView2 user agent, the request time and, under the default referrer policy, the app's origin. No request text or file data is involved.

`app.security.csp` is `null`, so nothing in the configuration stops the frontend from loading other remote resources either.

**With networking off:** the font falls back to a local face and the app works.

**Action:** ship the font files in the bundle (or use a system font stack), and set a CSP such as `default-src 'self'` so a future remote resource fails loudly instead of silently phoning out.

## 2. Gemini intent request — verified, default off

**Caller:** `agent/gemini.rs`. The provider is built in `agent::build_default` only when `AI_MODE=cloud`. If `GEMINI_API_KEY` is missing from both the environment and a local `.env`, startup falls back to the keyword brain and nothing is sent.

**Request:** `POST https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent`. `{model}` defaults to `gemini-3.8-flash` and is overridable with `DIGIPET_CLOUD_MODEL`. The URL is a compiled-in constant plus that name; no part of it comes from user input or model output.

**Headers:**

| Header | Value | Source |
|---|---|---|
| `content-type` | `application/json` | set in `post` |
| `x-goog-api-key` | the API key (secret; never logged, and `Debug` is redacted) | set in `post` |
| `user-agent` | `ureq/3.4.0` | ureq default |
| `accept` | `*/*` | ureq default |
| `accept-encoding` | `gzip` | ureq default (`gzip` feature enabled) |
| `content-length`, `host` | — | transport |

**Body** (`build_payload`, a pure function of the request):

```json
{
  "systemInstruction": { "parts": [ { "text": "<SYSTEM_PROMPT, a compiled-in constant>" } ] },
  "contents": [ { "role": "user", "parts": [ { "text": "Current time is <epoch> epoch seconds.\n\nUser request: <request>\n\nJSON:" } ] } ],
  "generationConfig": { "temperature": 0.0, "maxOutputTokens": 512 }
}
```

`generationConfig.responseMimeType: "application/json"` is added when `DIGIPET_LLM_CONSTRAIN` is set. There are no query parameters.

**What `<request>` can be:**

- **Typed text** from the panel.
- **The Whisper or SAPI transcript of speech.** Voice reaches the same engine through `voice/mod.rs` → `handle_utterance`. The audio itself is never sent, but the words recognised from it are.
- **Not** an answer to a pending "which one?" question. `engine::answer` resolves those locally with `clarify::resolve`. Only a reply that resolves as a *new* request (`Resolution::NewRequest`, or a replacement in `continue_resolved`) starts a fresh run, and that new request text is sent.
- **Not** a low-confidence transcript when `DIGIPET_MIN_CONFIDENCE` is set. That gate runs before the provider is consulted. It is unset by default.

**What cannot be sent:** filenames, paths, file ids, search results, candidate lists and file contents. This holds at three levels:

1. `build_payload` takes `&str`, not a context, so it cannot read history. `the_payload_carries_the_static_prompt_and_the_request_and_nothing_else` asserts the complete payload: exactly two text fields, the constant prompt and the rendered request.
2. `CloudLlmProvider::decide_at` answers locally whenever the context has history.
3. Since Phase 1, `engine::next_action` hands every provider a context rebuilt from the request alone and never consults a provider after the first step. `agent/isolation_tests.rs` drives the real engine and the benchmark harness and fails if a provider is ever shown history, a candidate name or an id.

**Retries:** up to 3 attempts on HTTP 429 or 503, with backoff from 1.2 s. The same payload is resent. Other failures are not retried.

**With networking off:** the request fails with `AgentError::Unreachable` and the user sees "I could not work out what to do." There is no per-request fallback to the keyword brain; that fallback happens only at startup when the key is missing.

**Configuration-dependent:** ureq reads `HTTP_PROXY` / `HTTPS_PROXY` / `ALL_PROXY` by default (`Proxy::try_from_env`). If the environment sets one, this request goes through that proxy.

## 3. Whisper model download — verified, user-initiated

**Caller:** `voice/model.rs::download`, reached only from the `voice_model_download` Tauri command (the panel's Download button). It is never called at startup.

**Request:** `GET https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-{tiny|base|small}.en-q5_1.bin`. The model is chosen by `DIGIPET_WHISPER_MODEL` and defaults to `tiny.en`. There is no body and there are no query parameters. Headers are the ureq defaults listed above.

**Data sent:** nothing derived from the user or their files. The host learns the IP address, the user agent, the time, and which model size was requested.

**Not established statically:** the final host. Hugging Face `resolve` URLs normally redirect to a CDN, and ureq follows up to 10 redirects by default, so the bytes may come from a host other than `huggingface.co`.

**Integrity:** the file is checked for minimum size and the ggml/GGUF magic number. No SHA-256 is pinned (the module documents this as deliberate), so trust on first download rests on TLS alone.

**With networking off:** the download fails and the panel reports it. Typing still works; voice falls back to SAPI.

## 4. Ollama — verified, benchmark-only

**Caller:** `agent/ollama.rs`. Nothing in the product constructs it: `build_default` builds only the cloud provider or the keyword provider. It is reached from `bench_intent_model`, which is `#[ignore]`d and run by hand.

**Requests:**

- `POST {base}/api/generate`, where `{base}` is `DIGIPET_LLM_URL` or `http://localhost:11434`.
- **Decide:** keys `model`, `system`, `prompt`, `stream`, `keep_alive`, `options`, plus optional `format` and `think`. `prompt` is the clock and the request only. Pinned by `the_body_carries_the_request_and_nothing_else`.
- **Unload:** the same endpoint with an empty prompt and `keep_alive: 0`.

**Phase 1 change:** this prompt used to render every earlier search result as `name (id: ...)`, so a local model could see the candidates and choose among them. That channel is removed: `user_prompt` now takes `&str`, and the engine no longer consults any provider after the first step.

**Risk:** `DIGIPET_LLM_URL` accepts any host over plain HTTP. Pointed at a remote machine, benchmark inputs would cross the network unencrypted. They are synthetic cases from `benchmarks/intent_cases.json`, not user data.

## Other network-capable surfaces

- **`tauri-plugin-opener`** is registered in `lib.rs`, and `capabilities/default.json` grants `opener:default`. That capability is scoped to a window labelled `main`, and no such window exists (the windows are `panel` and `tag`). Neither the frontend nor the Rust code calls the opener. **Not established:** whether the panel or tag window can reach it. If DigiPet does not need it, removing the plugin closes the question.
- **SAPI fallback** (`voice/sapi.rs`) uses `SpSharedRecognizer`, the Windows shared desktop recognizer. DigiPet sends nothing itself. **Not established:** whether the operating system's speech stack sends audio anywhere, which depends on Windows and its privacy settings.
- **WebView2 and Windows** may make their own requests (runtime updates, SmartScreen and similar). These are outside DigiPet's code and **not established**.

## Outstanding risks

1. **Google Fonts on every launch.** Verified, default on, contradicts the README. The highest-priority fix.
2. **No CSP.** The frontend could load any remote resource without a configuration change.
3. **Gemini sends spoken words when enabled.** Opt-in and documented as "typed requests"; the transcript path should be documented explicitly.
4. **No pinned model hash.** First-download integrity rests on TLS.
5. **Proxy environment variables** reroute every ureq request without any configuration in DigiPet itself.
6. **Opener capability scope** is unresolved; the plugin is apparently unused.
7. **OS, SAPI and WebView2 traffic** is outside this audit.

Full offline operation is **not** claimed. Normal retrieval with `AI_MODE` unset makes no request from DigiPet's Rust code, but the current frontend contacts Google Fonts on launch, and the OS-level behaviour above has not been verified.
