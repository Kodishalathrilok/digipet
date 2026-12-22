# DigiPet

A cat lives on your Windows desktop. Ask it for a file — by typing or by
speaking — and it walks across the screen and drops a copy on your Desktop.

Everything runs locally. No cloud, no accounts, no API keys, no telemetry.
Nothing leaves the machine.

---

## Run it

```bash
cd digipet-app
npm install
npm run tauri dev
```

The cat appears immediately. There is no window to open and nothing in the
taskbar.

> **Use `npm run tauri dev`, not `cargo run`.** A debug build loads the UI from
> the Vite dev server, so running the binary on its own gives you a cat and a
> blank request panel.

## Use it

| | |
|---|---|
| **Ctrl+Shift+D** *(hold)* | Push-to-talk. Hold, speak, release. |
| **Ctrl+Shift+F** | Show/hide the request panel for typing. |
| **Esc** | Hide the panel. |
| **Drag the cat** | Pick it up and put it somewhere else. |
| **Drop files on the cat** | Sends them to the Recycle Bin, after a confirmation. |

Both hotkeys are global — they work whatever window you are in.

Say or type:

```
get my resume
find my resume          (reports where it is, without fetching)
fetch the shopping list
```

**Say "get", not "fetch".** On live audio `fetch` is misheard 15 times out of 16
— as "that's", "thanks", "catch". `get` has a harder onset and survives. Both
are supported; only one is reliable out loud.

### When it asks which one

If several files match, DigiPet lists them and waits. Answer in the same box —
no need to repeat the request:

```
you   get my resume
cat   I found a few that match. Which one?
        1. Resume.pdf
        2. Resume (2).pdf
        3. Resume_2026.pdf
you   Resume(2)          ← or "the second one", or "2026", or click it
cat   🐈 delivers Resume (2).pdf
```

An answer it cannot pin to exactly one file leaves the question open rather
than guessing. Typing a fresh command instead (`get my invoice`) abandons the
question and starts over.

---

## What it does

1. **Indexes your files.** Names, sizes and dates from Desktop, Documents and
   Downloads. It never opens a file — no contents, no PDF parsing, no OCR.
2. **Understands the request.** Finds the command verb and reads the subject
   from the words after it, so "um, hi, get my resume" still works.
3. **Searches deterministically.** Exact name beats near-match beats prefix
   beats partial. No AI in this step; the same question gives the same answer
   every time.
4. **Asks when it is not sure.** Two close matches, or a request where most of
   the words landed nowhere, becomes a question instead of a guess.
5. **Delivers.** A portal opens, the cat walks over, picks the file up, carries
   it back and drops it. The copy happens at the moment of the drop.

---

## Feature status

### Implemented and usable

- Desktop cat: walks, idles, sleeps, draggable, click-through everywhere else
- Global push-to-talk hotkey and a typed request panel
- Local file indexing (SQLite + FTS5) with a live filesystem watcher
- Deterministic search and ranking
- Ambiguity protection, and a query-coverage floor for misheard commands
- Six-tool agent boundary — no shell, no arbitrary paths
- Delivery: eleven-stage state machine, never overwrites, never leaves a
  half-file
- Drag-and-drop to the Recycle Bin
- Clarification you can answer in the same box, by name, position or keyword
- Hand-drawn animation: the cat walks into a portal to fetch, tilts its head
  with question marks while it waits for your answer, and yawns, stretches and
  curls up after five minutes idle (`DIGIPET_SLEEP_AFTER` to change that)
- 245 automated tests and a 110-case retrieval benchmark

### Implemented but experimental

- **Speech recognition.** Local Whisper (`tiny.en`). It works, but on live
  microphone audio it reaches the right file about **31%** of the time. The
  cause is isolated to the model against a given speaker — a laptop array and a
  headset scored identically — not to the microphone or to anything downstream.
  **Type when it matters.**
- **Cat states.** Four hand-drawn clips cover resting, fetching, asking and
  sleeping. The remaining application states — listening, transcribing,
  confirming a drop — share the resting pose, so it is four visible states
  rather than nine.

### Planned

- A real local language model in place of the keyword matcher. The provider
  seam and the tool boundary are built and tested; the current brain handles
  "get my resume" and not "grab that thing I was editing before lunch".
- Configurable folders (currently fixed to Desktop / Documents / Downloads)
- macOS support — the OS-specific code sits behind one trait, but no backend
  is written
- Artwork for the states that still share the resting pose

---

## Architecture

```
Ctrl+Shift+D  ──►  WM_HOTKEY (platform/windows.rs)
                        │
                        ▼
                  OverlayEvent::TalkPressed / TalkReleased
                        │
                        ▼
   microphone ──►  voice/capture.rs ──►  voice/whisper.rs ──► transcript
                                                                  │
   panel text ──────────────────────────────────────────────┐     │
                                                            ▼     ▼
                                            agent/command.rs (intent + query)
                                                            │
                                            agent/mock.rs   │  proposes
                                                            ▼
                                            agent/router.rs │  disposes
                                                            ▼
                                            files/search.rs │  ranks
                                                            ▼
                                        delivery/manager.rs │  walks the cat
                                                            ▼
                                     delivery/filesystem.rs │  copies the bytes
```

Typing and speaking converge on the same call. There is no separate path for
either.

**Two windows, not one.** The cat is drawn by native Win32 layered windows, not
by the webview — a full-work-area transparent WebView2 surface idled at 67% of a
CPU core. One window draws the cat and is permanently invisible to the mouse; a
second, cut to the cat's exact solid shape, catches clicks and file drops.

**An agent proposes; the app disposes.** Six operations exist — search files,
search projects, get file details, start/check/cancel a delivery — and that list
is the entire security surface. No shell, no read-any-path, no delete, no
network. Files are opaque IDs and the destination is the word "Desktop", which
the app resolves itself. There is no route from model output to an arbitrary
path.

---

## Speech model

The speech model is a ~75 MB file, downloaded once on request — never silently,
and never at startup. Open the panel (**Ctrl+Shift+F**) and use the Download
button.

Typing works with no model installed. If the model is missing, DigiPet falls
back to the speech recogniser built into Windows, which is less accurate on
filenames.

---

## Development

```bash
cd digipet-app/src-tauri
cargo test --lib
```

```bash
cargo test --lib bench::retrieval -- --nocapture
```

The retrieval benchmark runs 110 requests against 70 deliberately confusable
files. It hard-asserts only that **zero wrong files are delivered**; every other
rate is printed rather than asserted, so a weakness shows up as a number instead
of being tuned away.

Manual tests that need a microphone or a person are `#[ignore]`d:

```bash
cargo test --lib -- --ignored --nocapture manual_pipeline_trace
```

That one prints every stage of a spoken command — audio levels, transcript,
parsed intent, candidate scores, ambiguity decision, delivery — which is how you
tell *which layer* lost a request rather than guessing.

---

## Current limitations

- **Windows only.**
- **Voice is ~31% accurate on live speech.** Known, measured, unfixed.
- **Delivering a file makes the next request for it ambiguous.** The copy lands
  in an indexed folder, so there are then two files with that name and DigiPet
  correctly asks which one you meant.
- **The index covers three fixed folders** and is not configurable yet.
- **The packaged-installer asset path is untested.** Run from source.
