"""Browser Web UI for Voice Cloning Studio — a single self-contained page.

Served by the API at ``GET /`` (see :mod:`voice_studio.api`), the page
drives the same JSON endpoints the CLI and curl tours use, so there is
no second implementation of any studio operation: the browser is just
another API client.

- **Analyse** a reference WAV into a speaker profile (with the
  reference-quality verdict) and save it to the library.
- **Library** — list the saved voices, pick one to speak/clone/verify
  with.
- **Speak** — type text, pick a style, optionally parse it as SSML,
  add a pronunciation lexicon (``word=spelling`` pairs) and tick
  audio effects (echo, reverb, fade, loudness)
  markup, hear the cloned voice in the browser and download the WAV.
- **Clone** — reshape a recording into the selected voice.
- **Verify** — check a clip against the selected voice.
- **Dialogue** — render a ``[voice]``-tagged script as a conversation
  between library voices, with a gap or a crossfade between turns.
- **Narration** — render a long-form document (``# `` title,
  ``## `` chapters, ``@voice``/``@style`` directives) as an audiobook
  chapter, with chapter/paragraph gaps and downloadable SRT captions.

Everything is dependency-free: plain HTML/CSS/JS, no CDN, no build
step. Audio travels as base64 WAV, exactly as the API documents.
"""

from __future__ import annotations

WEBUI_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Voice Cloning Studio</title>
<style>
  body { font-family: system-ui, sans-serif; max-width: 760px; margin: 2em auto;
         padding: 0 1em; color: #222; line-height: 1.5; }
  h1 { font-size: 1.6em; margin-bottom: 0.2em; }
  h2 { font-size: 1.2em; border-bottom: 1px solid #ddd; padding-bottom: 0.2em; }
  section { margin-bottom: 2em; }
  label { display: block; margin: 0.5em 0 0.2em; font-weight: 600; }
  input[type=text], textarea, select { width: 100%; box-sizing: border-box;
    padding: 0.4em; font: inherit; }
  textarea { min-height: 4em; }
  button { padding: 0.5em 1em; font: inherit; cursor: pointer; margin-top: 0.6em; }
  button:disabled { opacity: 0.5; cursor: default; }
  .row { display: flex; gap: 0.5em; align-items: center; flex-wrap: wrap; }
  .row > * { flex: 1 1 auto; }
  #status { background: #f6f6f6; border: 1px solid #ddd; padding: 0.6em;
    min-height: 1.5em; white-space: pre-wrap; }
  #status.error { background: #fdecea; border-color: #e0a19a; }
  #status.ok { background: #eaf6ec; border-color: #9cc79f; }
  .voice { cursor: pointer; padding: 0.4em 0.6em; border: 1px solid #ddd;
    margin: 0.3em 0; border-radius: 4px; }
  .voice.selected { border-color: #2a7ae2; background: #eaf2fd; }
  audio { width: 100%; margin-top: 0.6em; }
  .muted { color: #666; font-size: 0.9em; }
  pre { background: #f6f6f6; padding: 0.6em; overflow-x: auto; font-size: 0.85em; }
</style>
</head>
<body>
<h1>Voice Cloning Studio</h1>
<p class="muted">Clone a voice from a short reference clip, then speak any
text in it — all locally, through the studio API. Pick a voice from the
library, or analyse a new reference first.</p>

<div id="status" role="status">Ready.</div>

<section id="auth-section">
  <h2>API token</h2>
  <p class="muted">Only needed when the server was started with
  <code>--token</code> (or <code>VOICE_STUDIO_TOKEN</code>). The token is
  kept in this tab only (session storage) and sent as an
  <code>Authorization: Bearer</code> header with every API call.</p>
  <input id="api-token" type="password" placeholder="API token (leave blank if the server is open)" autocomplete="off">
  <button id="save-token-btn" type="button">Save token</button>
  <button id="clear-token-btn" type="button">Clear token</button>
</section>

<section id="library-section">
  <h2>1. Library — pick a voice</h2>
  <button id="refresh-voices" type="button">Refresh voices</button>
  <div id="voices"><p class="muted">No voices loaded yet.</p></div>
  <p class="muted">Selected voice: <strong id="selected-voice">none</strong></p>
</section>

<section id="analyze-section">
  <h2>2. Analyse a reference clip</h2>
  <label for="analyze-file">Reference WAV (3+ seconds works best)</label>
  <input id="analyze-file" type="file" accept=".wav,audio/wav">
  <label for="analyze-name">Voice name</label>
  <input id="analyze-name" type="text" placeholder="alice">
  <div class="row">
    <label><input id="analyze-denoise" type="checkbox"> Denoise before analysing</label>
  </div>
  <button id="analyze-btn" type="button">Analyse</button>
  <pre id="analyze-result" hidden></pre>
  <button id="save-voice-btn" type="button" hidden>Save this voice to the library</button>
</section>

<section id="speak-section">
  <h2>3. Speak text in the selected voice</h2>
  <label for="speak-text">Text</label>
  <textarea id="speak-text">Hello from the Voice Cloning Studio.</textarea>
  <div class="row">
    <div>
      <label for="speak-style">Style</label>
      <select id="speak-style">
        <option value="neutral">neutral</option>
        <option value="happy">happy</option>
        <option value="excited">excited</option>
        <option value="sad">sad</option>
        <option value="angry">angry</option>
        <option value="calm">calm</option>
      </select>
    </div>
    <div>
      <label for="speak-seed">Seed</label>
      <input id="speak-seed" type="text" value="0">
    </div>
    <div>
      <label for="speak-ssml">SSML markup</label>
      <label><input id="speak-ssml" type="checkbox"> Parse text as SSML</label>
    </div>
    <div>
      <label for="speak-lexicon">Pronunciation lexicon</label>
      <input id="speak-lexicon" type="text" placeholder="SQL=sequel, Muse=myooz" value="">
    </div>
    <div>
      <label>Audio effects</label>
      <label><input class="speak-effect" type="checkbox" value="echo"> Echo</label>
      <label><input class="speak-effect" type="checkbox" value="reverb"> Reverb</label>
      <label><input class="speak-effect" type="checkbox" value="fade"> Fade</label>
      <label><input class="speak-effect" type="checkbox" value="loudness"> Loudness</label>
    </div>
  </div>
  <button id="speak-btn" type="button">Speak</button>
  <div id="speak-out" hidden>
    <audio id="speak-audio" controls></audio>
    <p><a id="speak-download" download="spoken.wav">Download WAV</a></p>
    <pre id="speak-result"></pre>
  </div>
</section>

<section id="clone-section">
  <h2>4. Clone a recording into the selected voice</h2>
  <label for="clone-file">Source WAV</label>
  <input id="clone-file" type="file" accept=".wav,audio/wav">
  <button id="clone-btn" type="button">Clone</button>
  <div id="clone-out" hidden>
    <audio id="clone-audio" controls></audio>
    <p><a id="clone-download" download="cloned.wav">Download WAV</a></p>
    <pre id="clone-result"></pre>
  </div>
</section>

<section id="verify-section">
  <h2>5. Verify a clip against the selected voice</h2>
  <label for="verify-file">Clip WAV</label>
  <input id="verify-file" type="file" accept=".wav,audio/wav">
  <button id="verify-btn" type="button">Verify</button>
  <pre id="verify-result" hidden></pre>
</section>

<section id="dialogue-section">
  <h2>6. Render a dialogue between library voices</h2>
  <label for="dialogue-script">Script (one turn per line, tagged with its voice)</label>
  <textarea id="dialogue-script">[alice] Hello, Bob. Did you see the launch?
[bob:excited] I did! The whole dome was shaking.</textarea>
  <div class="row">
    <div>
      <label for="dialogue-gap">Gap between turns (seconds)</label>
      <input id="dialogue-gap" type="text" value="0.4">
    </div>
    <div>
      <label for="dialogue-crossfade">Crossfade instead (milliseconds, 0 = gap)</label>
      <input id="dialogue-crossfade" type="text" value="0">
    </div>
  </div>
  <button id="dialogue-btn" type="button">Render dialogue</button>
  <div id="dialogue-out" hidden>
    <audio id="dialogue-audio" controls></audio>
    <p><a id="dialogue-download" download="dialogue.wav">Download WAV</a></p>
    <pre id="dialogue-result"></pre>
  </div>
</section>

<section id="narration-section">
  <h2>7. Render a narration document</h2>
  <label for="narration-document">Document (# title, ## chapters, @voice / @style directives)</label>
  <textarea id="narration-document"># Mars Log
@voice alice
@style calm

## Chapter One: Arrival
The dome lights came on at dawn. Nobody had slept.

## Chapter Two: The Storm
@voice bob
@style excited
Dust rolled over the ridge like a red tide.</textarea>
  <div class="row">
    <div>
      <label for="narration-voice">Default voice (chapters without @voice)</label>
      <input id="narration-voice" type="text" placeholder="alice" value="">
    </div>
    <div>
      <label for="narration-chapter-gap">Gap between chapters (seconds)</label>
      <input id="narration-chapter-gap" type="text" value="1.0">
    </div>
    <div>
      <label for="narration-paragraph-gap">Gap between paragraphs (seconds)</label>
      <input id="narration-paragraph-gap" type="text" value="0.6">
    </div>
    <div>
      <label>Captions</label>
      <label><input id="narration-srt" type="checkbox" checked> Include SRT captions</label>
    </div>
  </div>
  <button id="narration-btn" type="button">Render narration</button>
  <div id="narration-out" hidden>
    <audio id="narration-audio" controls></audio>
    <p><a id="narration-download" download="narration.wav">Download WAV</a>
    <a id="narration-srt-download" download="narration.srt" hidden>Download SRT</a></p>
    <pre id="narration-result"></pre>
  </div>
</section>

<script>
"use strict";

const $ = (id) => document.getElementById(id);
const statusEl = $("status");
let selectedVoice = null;
let lastProfile = null;

// The API token (when the server requires one) lives in session
// storage: it survives a reload of this tab, never touches disk,
// and is cleared with the tab. Empty means "the server is open".
function authHeaders() {
  const token = sessionStorage.getItem("voice-studio-token") || "";
  return token ? {"Authorization": "Bearer " + token} : {};
}

function setStatus(message, kind) {
  statusEl.textContent = message;
  statusEl.className = kind || "";
}

async function apiCall(path, body) {
  const response = await fetch(path, {
    method: "POST",
    headers: Object.assign({"Content-Type": "application/json"}, authHeaders()),
    body: JSON.stringify(body),
  });
  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.error || ("request failed: " + response.status));
  }
  return data;
}

function fileToBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.split(",", 2)[1]);
    reader.onerror = () => reject(new Error("could not read file"));
    reader.readAsDataURL(file);
  });
}

function showAudio(outId, audioId, downloadId, wavBase64, resultId, result) {
  $(audioId).src = "data:audio/wav;base64," + wavBase64;
  $(downloadId).href = "data:audio/wav;base64," + wavBase64;
  $(resultId).textContent = JSON.stringify(result, null, 2);
  $(outId).hidden = false;
}

async function refreshVoices() {
  try {
    const response = await fetch("/v1/voices", {headers: authHeaders()});
    const data = await response.json();
    const box = $("voices");
    box.innerHTML = "";
    if (!data.voices || data.voices.length === 0) {
      box.innerHTML = "<p class='muted'>Library is empty — analyse a reference clip below.</p>";
      return;
    }
    for (const voice of data.voices) {
      const div = document.createElement("div");
      div.className = "voice" + (voice.name === selectedVoice ? " selected" : "");
      div.textContent = voice.name + " — " + voice.summary;
      div.addEventListener("click", () => {
        selectedVoice = voice.name;
        $("selected-voice").textContent = voice.name;
        refreshVoices();
        setStatus("Selected voice: " + voice.name, "ok");
      });
      box.appendChild(div);
    }
  } catch (err) {
    setStatus("Could not load the library: " + err.message, "error");
  }
}

function requireVoice() {
  if (!selectedVoice) {
    throw new Error("pick a voice from the library first");
  }
  return selectedVoice;
}

function requireFile(inputId) {
  const file = $(inputId).files[0];
  if (!file) {
    throw new Error("choose a WAV file first");
  }
  return file;
}

$("refresh-voices").addEventListener("click", refreshVoices);

$("analyze-btn").addEventListener("click", async () => {
  try {
    const file = requireFile("analyze-file");
    const name = $("analyze-name").value.trim();
    setStatus("Analysing " + file.name + " …");
    const data = await apiCall("/v1/analyze", {
      wav_base64: await fileToBase64(file),
      name: name || undefined,
      denoise: $("analyze-denoise").checked,
    });
    lastProfile = data.profile;
    $("analyze-result").hidden = false;
    $("analyze-result").textContent = JSON.stringify(data, null, 2);
    $("save-voice-btn").hidden = false;
    const quality = data.quality ? data.quality.verdict : "unknown";
    setStatus(
      "Analysed " + (data.profile.name || "voice") + ": "
      + data.profile.mean_f0.toFixed(0) + " Hz, "
      + data.n_frames + " frames, quality " + quality + ".",
      "ok",
    );
  } catch (err) {
    setStatus("Analyse failed: " + err.message, "error");
  }
});

$("save-voice-btn").addEventListener("click", async () => {
  try {
    if (!lastProfile) {
      throw new Error("analyse a clip first");
    }
    const data = await apiCall("/v1/voices", {profile: lastProfile});
    setStatus("Saved voice '" + data.voice.name + "' to the library.", "ok");
    selectedVoice = data.voice.name;
    $("selected-voice").textContent = selectedVoice;
    await refreshVoices();
  } catch (err) {
    setStatus("Save failed: " + err.message, "error");
  }
});

$("speak-btn").addEventListener("click", async () => {
  try {
    const voice = requireVoice();
    const text = $("speak-text").value.trim();
    if (!text) {
      throw new Error("type some text first");
    }
    const seed = parseInt($("speak-seed").value, 10);
    if (Number.isNaN(seed)) {
      throw new Error("seed must be an integer");
    }
    // Lexicon entries are "word=spelling" pairs, comma-separated;
    // an empty field sends no lexicon at all.
    const lexicon = {};
    const lexiconRaw = $("speak-lexicon").value.trim();
    if (lexiconRaw) {
      for (const part of lexiconRaw.split(",")) {
        const eq = part.indexOf("=");
        if (eq < 1 || !part.slice(eq + 1).trim()) {
          throw new Error("lexicon entries look like word=spelling, separated by commas");
        }
        lexicon[part.slice(0, eq).trim()] = part.slice(eq + 1).trim();
      }
    }
    const effects = [...document.querySelectorAll(".speak-effect:checked")]
      .map((el) => el.value);
    setStatus("Speaking as " + voice + " …");
    const data = await apiCall("/v1/speak", {
      voice: voice,
      text: text,
      style: $("speak-style").value,
      seed: seed,
      ssml: $("speak-ssml").checked,
      lexicon: lexiconRaw ? lexicon : undefined,
      effects: effects,
    });
    showAudio("speak-out", "speak-audio", "speak-download", data.wav_base64,
      "speak-result", {
        duration_s: data.duration_s, mean_f0: data.mean_f0,
        similarity: data.similarity, style: data.style, ssml: data.ssml,
        lexicon_entries: data.lexicon_entries, effects: data.effects,
      });
    setStatus(
      "Spoke " + data.n_words + " words in " + data.duration_s.toFixed(1)
      + " s (similarity " + data.similarity.toFixed(3) + ").",
      "ok",
    );
  } catch (err) {
    setStatus("Speak failed: " + err.message, "error");
  }
});

$("clone-btn").addEventListener("click", async () => {
  try {
    const voice = requireVoice();
    const file = requireFile("clone-file");
    setStatus("Cloning " + file.name + " into " + voice + " …");
    const data = await apiCall("/v1/clone", {
      voice: voice,
      wav_base64: await fileToBase64(file),
    });
    showAudio("clone-out", "clone-audio", "clone-download", data.wav_base64,
      "clone-result", {
        duration_s: data.duration_s, source_f0: data.source_f0,
        target_f0: data.target_f0, similarity: data.similarity,
      });
    setStatus(
      "Cloned: " + data.source_f0.toFixed(0) + " Hz → "
      + data.target_f0.toFixed(0) + " Hz (similarity "
      + data.similarity.toFixed(3) + ").",
      "ok",
    );
  } catch (err) {
    setStatus("Clone failed: " + err.message, "error");
  }
});

$("verify-btn").addEventListener("click", async () => {
  try {
    const voice = requireVoice();
    const file = requireFile("verify-file");
    setStatus("Verifying " + file.name + " against " + voice + " …");
    const data = await apiCall("/v1/verify", {
      voice: voice,
      wav_base64: await fileToBase64(file),
    });
    $("verify-result").hidden = false;
    $("verify-result").textContent = JSON.stringify(data, null, 2);
    setStatus(
      data.accepted
        ? "Accepted: this clip matches " + voice + " (similarity "
          + data.similarity.toFixed(3) + ")."
        : "Rejected: this clip does not match " + voice + " (similarity "
          + data.similarity.toFixed(3) + ").",
      data.accepted ? "ok" : "error",
    );
  } catch (err) {
    setStatus("Verify failed: " + err.message, "error");
  }
});

$("dialogue-btn").addEventListener("click", async () => {
  try {
    const script = $("dialogue-script").value.trim();
    if (!script) {
      throw new Error("type a dialogue script first");
    }
    const gap = parseFloat($("dialogue-gap").value);
    if (Number.isNaN(gap) || gap < 0) {
      throw new Error("gap must be a non-negative number of seconds");
    }
    const crossfade = parseFloat($("dialogue-crossfade").value);
    if (Number.isNaN(crossfade) || crossfade < 0) {
      throw new Error("crossfade must be a non-negative number of milliseconds");
    }
    setStatus("Rendering dialogue …");
    const data = await apiCall("/v1/dialogue", {
      script: script,
      gap_s: gap,
      crossfade_ms: crossfade,
    });
    showAudio("dialogue-out", "dialogue-audio", "dialogue-download", data.wav_base64,
      "dialogue-result", {
        duration_s: data.duration_s, n_lines: data.n_lines,
        n_words: data.n_words, mean_similarity: data.mean_similarity,
        lines: data.lines,
      });
    setStatus(
      "Rendered " + data.n_lines + " turns in " + data.duration_s.toFixed(1)
      + " s (mean similarity " + data.mean_similarity.toFixed(3) + ").",
      "ok",
    );
  } catch (err) {
    setStatus("Dialogue failed: " + err.message, "error");
  }
});

$("narration-btn").addEventListener("click", async () => {
  try {
    const document = $("narration-document").value.trim();
    if (!document) {
      throw new Error("type a narration document first");
    }
    const chapterGap = parseFloat($("narration-chapter-gap").value);
    if (Number.isNaN(chapterGap) || chapterGap < 0) {
      throw new Error("chapter gap must be a non-negative number of seconds");
    }
    const paragraphGap = parseFloat($("narration-paragraph-gap").value);
    if (Number.isNaN(paragraphGap) || paragraphGap < 0) {
      throw new Error("paragraph gap must be a non-negative number of seconds");
    }
    const defaultVoice = $("narration-voice").value.trim();
    setStatus("Rendering narration …");
    const data = await apiCall("/v1/narrate", {
      document: document,
      default_voice: defaultVoice || undefined,
      chapter_gap_s: chapterGap,
      paragraph_gap_s: paragraphGap,
      srt: $("narration-srt").checked,
    });
    showAudio("narration-out", "narration-audio", "narration-download", data.wav_base64,
      "narration-result", {
        title: data.title, duration_s: data.duration_s,
        n_chapters: data.n_chapters, n_words: data.n_words,
        mean_similarity: data.mean_similarity, chapters: data.chapters,
      });
    const srtLink = $("narration-srt-download");
    if (data.srt) {
      srtLink.href = "data:text/plain;charset=utf-8," + encodeURIComponent(data.srt);
      srtLink.hidden = false;
    } else {
      srtLink.hidden = true;
    }
    setStatus(
      "Rendered " + data.n_chapters + " chapters, " + data.n_words + " words in "
      + data.duration_s.toFixed(1) + " s (mean similarity "
      + data.mean_similarity.toFixed(3) + ").",
      "ok",
    );
  } catch (err) {
    setStatus("Narration failed: " + err.message, "error");
  }
});

if (sessionStorage.getItem("voice-studio-token")) {
  $("api-token").value = sessionStorage.getItem("voice-studio-token");
}
$("save-token-btn").addEventListener("click", () => {
  const token = $("api-token").value.trim();
  if (token) {
    sessionStorage.setItem("voice-studio-token", token);
    setStatus("API token saved for this tab.", "ok");
  } else {
    sessionStorage.removeItem("voice-studio-token");
    setStatus("No token entered — the server is treated as open.", "ok");
  }
  refreshVoices();
});
$("clear-token-btn").addEventListener("click", () => {
  sessionStorage.removeItem("voice-studio-token");
  $("api-token").value = "";
  setStatus("API token cleared for this tab.", "ok");
  refreshVoices();
});

refreshVoices();
</script>
</body>
</html>
"""
