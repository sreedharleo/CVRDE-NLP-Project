const micBtn = document.getElementById("micBtn");
const micBtnText = document.getElementById("micBtnText");
const waveformCanvas = document.getElementById("waveform");
const liveTranscriptBox = document.getElementById("liveTranscriptBox");
const liveTranscriptText = document.getElementById("liveTranscriptText");
const textForm = document.getElementById("textForm");
const textInput = document.getElementById("textInput");
const errorBanner = document.getElementById("errorBanner");
const statusBadge = document.getElementById("statusBadge");
const llmToggle = document.getElementById("llmToggle");

const bucketLabel = document.getElementById("bucketLabel");
const wakeWordPill = document.getElementById("wakeWordPill");
const confidenceBar = document.getElementById("confidenceBar");
const confidenceVal = document.getElementById("confidenceVal");
const runnerUpEl = document.getElementById("runnerUp");
const clarificationBox = document.getElementById("clarificationBox");
const clarificationText = document.getElementById("clarificationText");
const missingBadge = document.getElementById("missingBadge");
const templateForm = document.getElementById("templateForm");
const jsonOutput = document.getElementById("jsonOutput");

const tStt = document.getElementById("tStt");
const tClassify = document.getElementById("tClassify");
const tExtract = document.getElementById("tExtract");
const tTotal = document.getElementById("tTotal");

const copyJsonBtn = document.getElementById("copyJsonBtn");
const downloadJsonBtn = document.getElementById("downloadJsonBtn");
const historyFilter = document.getElementById("historyFilter");
const refreshHistoryBtn = document.getElementById("refreshHistoryBtn");
const historyBody = document.getElementById("historyBody");

let currentResult = null;
let isRecording = false;
let mediaRecorder = null;
let audioChunks = [];
let audioStream = null;
let audioCtx = null;
let animFrameId = null;
let recognition = null;
let liveSpeechText = "";

function showError(msg) {
  errorBanner.textContent = msg;
  errorBanner.classList.remove("hidden");
}

function clearError() {
  errorBanner.textContent = "";
  errorBanner.classList.add("hidden");
}

function setStatus(text, isBusy = false) {
  statusBadge.textContent = text;
  statusBadge.style.color = isBusy ? "#d29922" : "#3fb950";
}

function drawIdleWaveform() {
  const ctx = waveformCanvas.getContext("2d");
  ctx.clearRect(0, 0, waveformCanvas.width, waveformCanvas.height);
  ctx.strokeStyle = "#30363d";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(0, waveformCanvas.height / 2);
  ctx.lineTo(waveformCanvas.width, waveformCanvas.height / 2);
  ctx.stroke();
}

function startWaveform(stream) {
  audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  const source = audioCtx.createMediaStreamSource(stream);
  const analyser = audioCtx.createAnalyser();
  analyser.fftSize = 256;
  source.connect(analyser);

  const bufferLength = analyser.frequencyBinCount;
  const dataArray = new Uint8Array(bufferLength);
  const ctx = waveformCanvas.getContext("2d");

  function draw() {
    animFrameId = requestAnimationFrame(draw);
    analyser.getByteTimeDomainData(dataArray);
    ctx.fillStyle = "#1f2630";
    ctx.fillRect(0, 0, waveformCanvas.width, waveformCanvas.height);
    ctx.lineWidth = 2;
    ctx.strokeStyle = "#ff7b54";
    ctx.beginPath();

    const sliceWidth = waveformCanvas.width / bufferLength;
    let x = 0;
    for (let i = 0; i < bufferLength; i++) {
      const v = dataArray[i] / 128.0;
      const y = (v * waveformCanvas.height) / 2;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
      x += sliceWidth;
    }
    ctx.lineTo(waveformCanvas.width, waveformCanvas.height / 2);
    ctx.stroke();
  }
  draw();
}

function stopWaveform() {
  if (animFrameId) cancelAnimationFrame(animFrameId);
  animFrameId = null;
  if (audioCtx) {
    audioCtx.close().catch(() => {});
    audioCtx = null;
  }
  drawIdleWaveform();
}

function startWebSpeechPreview() {
  const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRec) return;
  liveSpeechText = "";
  recognition = new SpeechRec();
  recognition.lang = "en-US";
  recognition.interimResults = true;
  recognition.continuous = true;

  recognition.onresult = (event) => {
    let txt = "";
    for (let i = 0; i < event.results.length; i++) {
      txt += event.results[i][0].transcript + " ";
    }
    liveSpeechText = txt.trim();
    liveTranscriptText.textContent = liveSpeechText || "Listening...";
    liveTranscriptBox.classList.remove("hidden");
  };
  recognition.onerror = () => {};
  try {
    recognition.start();
  } catch (_) {}
}

function stopWebSpeechPreview() {
  if (recognition) {
    try { recognition.stop(); } catch (_) {}
    recognition = null;
  }
}

async function toggleRecording() {
  clearError();
  if (isRecording) {
    isRecording = false;
    micBtn.classList.remove("recording");
    micBtnText.textContent = "Start Voice Command";
    stopWebSpeechPreview();
    if (mediaRecorder && mediaRecorder.state !== "inactive") {
      mediaRecorder.stop();
    }
    return;
  }

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    showError("Microphone API is not supported in this browser. Use the text box below.");
    return;
  }

  try {
    audioStream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (err) {
    showError("Microphone permission denied or unavailable. Please allow mic access or type your command.");
    return;
  }

  audioChunks = [];
  isRecording = true;
  micBtn.classList.add("recording");
  micBtnText.textContent = "Stop & Process";
  liveTranscriptBox.classList.remove("hidden");
  liveTranscriptText.textContent = "Listening...";

  startWaveform(audioStream);
  startWebSpeechPreview();

  mediaRecorder = new MediaRecorder(audioStream);
  mediaRecorder.ondataavailable = (e) => {
    if (e.data && e.data.size > 0) audioChunks.push(e.data);
  };
  mediaRecorder.onstop = async () => {
    stopWaveform();
    audioStream.getTracks().forEach((t) => t.stop());

    const blob = new Blob(audioChunks, { type: mediaRecorder.mimeType || "audio/webm" });
    if (blob.size < 800) {
      if (liveSpeechText && liveSpeechText.length >= 2) {
        await submitText(liveSpeechText);
      } else {
        showError("Recorded audio was empty or too short. Please speak clearly and try again.");
      }
      return;
    }

    await submitAudio(blob);
  };

  mediaRecorder.start();
}

async function submitAudio(blob) {
  clearError();
  setStatus("Transcribing & Classifying...", true);
  try {
    const form = new FormData();
    form.append("audio", blob, "command.webm");
    form.append("use_llm_fallback", llmToggle.checked ? "true" : "false");

    const resp = await fetch("/command", { method: "POST", body: form });
    const data = await resp.json();
    if (!resp.ok) {
      // Fallback to browser Web Speech transcript if STT failed
      if (liveSpeechText && liveSpeechText.length >= 2) {
        await submitText(liveSpeechText);
        return;
      }
      throw new Error(data.detail || "Audio processing failed.");
    }
    renderResult(data);
    await loadHistory();
  } catch (err) {
    showError(err.message || "Failed to process audio command.");
  } finally {
    setStatus("Ready");
  }
}

async function submitText(text) {
  clearError();
  const trimmed = (text || "").trim();
  if (trimmed.length < 2) {
    showError("Command is too short. Please enter at least 2 characters.");
    return;
  }

  setStatus("Classifying...", true);
  try {
    const resp = await fetch("/classify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text: trimmed,
        use_llm_fallback: llmToggle.checked,
      }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "Classification failed.");
    renderResult(data);
    await loadHistory();
  } catch (err) {
    showError(err.message || "Failed to classify command.");
  } finally {
    setStatus("Ready");
  }
}

function renderResult(data) {
  currentResult = data;

  bucketLabel.textContent = data.bucket;
  bucketLabel.classList.toggle("unclear", data.bucket === "general_unclear");

  if (data.wake_word) {
    wakeWordPill.textContent = `wake: ${data.wake_word}`;
    wakeWordPill.classList.remove("hidden");
  } else {
    wakeWordPill.classList.add("hidden");
  }

  const pct = Math.round((data.confidence || 0) * 100);
  confidenceBar.style.width = `${pct}%`;
  confidenceVal.textContent = `${pct}%`;

  if (data.runner_up) {
    const rPct = Math.round((data.runner_up.confidence || 0) * 100);
    runnerUpEl.textContent = `Runner-up: ${data.runner_up.bucket} (${rPct}%)`;
  } else {
    runnerUpEl.textContent = "Runner-up: —";
  }

  if (data.clarification_question) {
    clarificationText.textContent = data.clarification_question;
    clarificationBox.classList.remove("hidden");
  } else {
    clarificationBox.classList.add("hidden");
  }

  const timings = data.timings_ms || {};
  tStt.textContent = `${timings.stt ?? 0} ms`;
  tClassify.textContent = `${timings.classify ?? 0} ms`;
  tExtract.textContent = `${timings.extract ?? 0} ms`;
  tTotal.textContent = `${timings.total ?? 0} ms`;

  renderTemplateForm(data.template || {}, data.missing_required || []);
  jsonOutput.textContent = JSON.stringify(data, null, 2);
}

function renderTemplateForm(template, missingRequired) {
  const missingSet = new Set(missingRequired);
  missingBadge.classList.toggle("hidden", missingSet.size === 0);
  templateForm.innerHTML = "";

  const entries = Object.entries(template);
  if (entries.length === 0) {
    templateForm.innerHTML = '<p class="muted">No template fields for this bucket.</p>';
    return;
  }

  for (const [key, val] of entries) {
    const group = document.createElement("div");
    group.className = "field-group" + (missingSet.has(key) ? " missing" : "");

    const label = document.createElement("label");
    label.textContent = missingSet.has(key) ? `${key} * (required)` : key;

    const input = document.createElement("input");
    input.type = "text";
    input.value = val === null || val === undefined ? "" : String(val);
    input.placeholder = "null";
    input.addEventListener("input", () => {
      const raw = input.value.trim();
      currentResult.template[key] = raw === "" ? null : raw;
      if (raw !== "" && missingSet.has(key)) {
        group.classList.remove("missing");
      }
      jsonOutput.textContent = JSON.stringify(currentResult, null, 2);
    });

    group.appendChild(label);
    group.appendChild(input);
    templateForm.appendChild(group);
  }
}

async function loadHistory() {
  const bucket = historyFilter.value;
  const url = bucket ? `/history?limit=50&bucket=${encodeURIComponent(bucket)}` : "/history?limit=50";
  try {
    const resp = await fetch(url);
    const data = await resp.json();
    const items = data.items || [];
    if (items.length === 0) {
      historyBody.innerHTML = '<tr><td colspan="6" class="muted">No commands recorded yet.</td></tr>';
      return;
    }

    historyBody.innerHTML = "";
    for (const item of items) {
      const tr = document.createElement("tr");
      const timeStr = item.timestamp ? new Date(item.timestamp).toLocaleTimeString() : "—";
      const confPct = Math.round((item.confidence || 0) * 100);
      const totalMs = item.timings_ms?.total ?? 0;
      tr.innerHTML = `
        <td>${timeStr}</td>
        <td>${item.input_mode || "text"}</td>
        <td>${escapeHtml(item.raw_text || "")}</td>
        <td><strong>${item.bucket}</strong></td>
        <td>${confPct}%</td>
        <td>${totalMs}</td>
      `;
      tr.addEventListener("click", () => renderResult(item));
      historyBody.appendChild(tr);
    }
  } catch (_) {}
}

function escapeHtml(str) {
  return str.replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
  }[c]));
}

micBtn.addEventListener("click", toggleRecording);

textForm.addEventListener("submit", (e) => {
  e.preventDefault();
  submitText(textInput.value);
});

copyJsonBtn.addEventListener("click", async () => {
  if (!currentResult) return;
  await navigator.clipboard.writeText(JSON.stringify(currentResult, null, 2));
  copyJsonBtn.textContent = "Copied!";
  setTimeout(() => (copyJsonBtn.textContent = "Copy JSON"), 1200);
});

downloadJsonBtn.addEventListener("click", () => {
  if (!currentResult) return;
  const blob = new Blob([JSON.stringify(currentResult, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `peaches-${currentResult.bucket}-${Date.now()}.json`;
  a.click();
  URL.revokeObjectURL(url);
});

historyFilter.addEventListener("change", loadHistory);
refreshHistoryBtn.addEventListener("click", loadHistory);

drawIdleWaveform();
loadHistory();
