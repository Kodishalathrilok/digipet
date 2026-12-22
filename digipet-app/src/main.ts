// DigiPet request panel.
//
// This layer does NOT render the cat. The cat is drawn by native layered
// windows from Rust, for a measured reason: a full-work-area transparent
// WebView2 surface idled at 67% of a core. This window is small, hidden by
// default, and shown only when the user asks for it or when the microphone
// opens.
//
// Its whole job is to send a request string to the same production pipeline
// that voice uses, and to display the real state coming back. There is no
// demo-only path here -- `agent_request` is the identical call the push-to-talk
// handler makes once Whisper has produced a transcript.
//
// That includes answering a question. When the cat asks which file was meant,
// the answer goes to `agent_request` like anything else; the engine holds the
// candidate list and matches against it. This panel never selects a file, and
// never sees a path -- it shows names and forwards text.

import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { getCurrentWindow } from "@tauri-apps/api/window";

type Activity =
  | "idle"
  | "listening"
  | "thinking"
  | "searching"
  | "answering"
  | "asking"
  | "delivering"
  | "success"
  | "error";

type ActivityPayload = {
  activity: Activity;
  label: string;
  detail: string;
};

/** Mirrors `AgentOutcome` in `agent/models.rs`, which is internally tagged
 *  with `outcome` and SCREAMING_SNAKE_CASE names. */
type AgentOutcome =
  | { outcome: "DELIVERING"; delivery_id: string; file_name: string; message: string }
  | { outcome: "NEEDS_CLARIFICATION"; message: string; options: string[] }
  | { outcome: "RESPONDED"; message: string }
  | { outcome: "FAILED"; message: string };

/** Mirrors `ModelState` in `voice/model.rs`, tagged with `state`. */
type ModelState =
  | { state: "MISSING" }
  | { state: "INCOMPLETE"; bytes: number }
  | { state: "INVALID"; reason: string }
  | { state: "DOWNLOADING"; received: number; total: number }
  | { state: "READY"; bytes: number };

/** Mirrors `ModelStatus` in `voice/model.rs`. */
type ModelStatus = {
  model: { name: string; file_name: string; approx_bytes: number };
  directory: string;
  state: ModelState;
};

/** What the panel is doing. `WAITING_FOR_CLARIFICATION` is the state whose
 *  absence was the bug: without it the panel had no idea the next thing typed
 *  was an answer rather than a new request. */
type PanelState =
  | "IDLE"
  | "SUBMITTING"
  | "WAITING_FOR_CLARIFICATION"
  | "COMPLETED"
  | "ERROR";

// This bundle serves two windows. The thought bubble is the main one; the file
// tag is the same code with `?view=tag`, which avoids a second Vite entry point
// that would have to be kept in step with this one.
const IS_TAG = new URLSearchParams(location.search).get("view") === "tag";

if (IS_TAG) {
  document.body.classList.add("view-tag");
  const tag = document.querySelector<HTMLElement>(".tag")!;
  const tagName = document.getElementById("tag-name") as HTMLSpanElement;
  void listen<string>("digipet://tag", (e) => {
    tagName.textContent = e.payload;
    // Restart the entrance each time, so a second delivery hops again rather
    // than silently swapping the text.
    tag.hidden = true;
    void tag.offsetWidth;
    tag.hidden = false;
  });
} else {
  runBubble();
}

function runBubble() {
const panel = document.querySelector<HTMLElement>(".bubble")!;
const labelEl = document.getElementById("label") as HTMLSpanElement;
const detailEl = document.getElementById("detail") as HTMLParagraphElement;
const listEl = document.getElementById("candidates") as HTMLOListElement;
const form = document.getElementById("form") as HTMLFormElement;
const input = document.getElementById("request") as HTMLInputElement;
const send = document.getElementById("send") as HTMLButtonElement;
const closeBtn = document.getElementById("close") as HTMLButtonElement;
const modelRow = document.getElementById("model") as HTMLDivElement;
const modelText = document.getElementById("model-text") as HTMLSpanElement;
const modelGet = document.getElementById("model-get") as HTMLButtonElement;

const ASK_PLACEHOLDER = "name it, or “the second one”…";
const IDLE_PLACEHOLDER = "get my resume…";

let state: PanelState = "IDLE";

function setState(next: PanelState) {
  state = next;
  panel.dataset.state = next;
  const waiting = next === "WAITING_FOR_CLARIFICATION";
  input.placeholder = waiting ? ASK_PLACEHOLDER : IDLE_PLACEHOLDER;
  send.title = waiting ? "Answer" : "Send";
  send.disabled = next === "SUBMITTING";
  input.disabled = next === "SUBMITTING";
}

/** Show the candidates the backend offered, numbered so "the second one" is a
 *  thing the user can actually say. Names only -- never paths. */
function showCandidates(options: string[]) {
  listEl.replaceChildren(
    ...options.map((name, i) => {
      const li = document.createElement("li");
      // The label may already carry a folder ("Resume.pdf — Downloads") where
      // the backend found the name alone would not identify one file.
      const pick = document.createElement("button");
      pick.type = "button";
      pick.textContent = name;
      pick.title = name; // long names are cut off with an ellipsis
      // Clicking is a shortcut for typing the name; it goes through the same
      // request path, so the backend still does the selecting.
      // Submit the position, not the label. Two files can share a display
      // name -- once DigiPet has delivered anything, the copy and the original
      // both read "Resume.pdf" -- and a position cannot be ambiguous.
      const choice = String(i + 1);
      pick.addEventListener("click", () => void submit(choice));
      li.append(pick);
      return li;
    }),
  );
  listEl.hidden = options.length === 0;
}

function clearCandidates() {
  listEl.replaceChildren();
  listEl.hidden = true;
}

// --- requests ------------------------------------------------------------

async function submit(request: string) {
  if (!request.trim() || state === "SUBMITTING") return;
  const wasWaiting = state === "WAITING_FOR_CLARIFICATION";
  setState("SUBMITTING");
  detailEl.textContent = wasWaiting ? "Checking that…" : "Working on it…";
  try {
    // The same command the voice path reaches after transcription. When a
    // question is outstanding the engine matches this against the candidates
    // it is already holding; when none is, it is an ordinary new request.
    const outcome = await invoke<AgentOutcome>("agent_request", { request });

    if (outcome.outcome === "NEEDS_CLARIFICATION") {
      showCandidates(outcome.options);
      detailEl.textContent = outcome.message;
      setState("WAITING_FOR_CLARIFICATION");
      input.value = "";
      input.focus();
      return;
    }

    clearCandidates();
    detailEl.textContent = outcome.message;
    setState(outcome.outcome === "FAILED" ? "ERROR" : "COMPLETED");
    input.value = "";
    input.focus();
  } catch (e) {
    clearCandidates();
    detailEl.textContent = String(e);
    setState("ERROR");
    input.focus(); // disabling it while submitting dropped the focus
  }
}

form.addEventListener("submit", (e) => {
  e.preventDefault();
  void submit(input.value);
});

// Escape hides the panel -- the same thing Ctrl+Shift+F does, but reachable
// without letting go of the keyboard.
window.addEventListener("keydown", (e) => {
  if (e.key === "Escape") void getCurrentWindow().hide();
});

closeBtn.addEventListener("click", () => void getCurrentWindow().hide());

// --- real application state ----------------------------------------------

void listen<ActivityPayload>("digipet://activity", (e) => {
  const { activity, label, detail } = e.payload;
  panel.dataset.activity = activity;
  labelEl.textContent = label;
  if (detail) detailEl.textContent = detail;

  // Voice can reach a question too, and when it does the panel has to enter
  // the same waiting state that typing produces -- otherwise a spoken request
  // that ends in "which one?" leaves the box in new-request mode.
  if (activity === "asking") {
    setState("WAITING_FOR_CLARIFICATION");
  } else if (
    state === "WAITING_FOR_CLARIFICATION" &&
    (activity === "delivering" || activity === "success" || activity === "error")
  ) {
    clearCandidates();
    setState(activity === "error" ? "ERROR" : "COMPLETED");
  }
});

// --- where the thought trail points --------------------------------------

// The bubble is clamped inside the screen, so near an edge its left corner is
// no longer over the cat. Rust says where the head is; the puffs move to suit.
void listen<number>("digipet://bubble-anchor", (e) => {
  const puffs = document.querySelector<HTMLElement>(".puffs");
  if (puffs) puffs.style.paddingLeft = `${Math.round(e.payload)}px`;
});

// --- speech model --------------------------------------------------------

async function refreshModel() {
  try {
    const status = await invoke<ModelStatus | null>("voice_model_status");
    if (!status || status.state.state === "READY") {
      modelRow.hidden = true;
      return;
    }
    modelRow.hidden = false;
    const mb = Math.round(status.model.approx_bytes / 1e6);
    modelText.textContent =
      status.state.state === "DOWNLOADING"
        ? "Downloading speech model…"
        : `Speech model (${status.model.name}, ~${mb} MB) not installed — typing still works.`;
    modelGet.disabled = status.state.state === "DOWNLOADING";
  } catch {
    // Voice unavailable entirely. Typing is unaffected, so say nothing here
    // rather than showing an error the user cannot act on.
    modelRow.hidden = true;
  }
}

modelGet.addEventListener("click", async () => {
  modelGet.disabled = true;
  modelText.textContent = "Downloading speech model…";
  try {
    await invoke("voice_model_download");
    modelText.textContent = "Speech model installed.";
    setTimeout(() => void refreshModel(), 1500);
  } catch (e) {
    modelText.textContent = `Download failed: ${e}`;
    modelGet.disabled = false;
  }
});

setState("IDLE");
void refreshModel();
input.focus();
}
