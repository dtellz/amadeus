const $ = (selector) => document.querySelector(selector);
const state = { status: null, activeJob: null, eventSource: null, elapsedTimer: null, jobStarted: null };

function formatBytes(bytes) {
  if (bytes === null || bytes === undefined || !Number.isFinite(bytes)) return "—";
  const units = ["B", "KiB", "MiB", "GiB"];
  let value = bytes, index = 0;
  while (value >= 1024 && index < units.length - 1) { value /= 1024; index += 1; }
  return `${value.toFixed(index >= 3 ? 1 : 0)} ${units[index]}`;
}

function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>'"]/g, ch => ({"&":"&amp;","<":"&lt;",">":"&gt;","'":"&#39;",'"':"&quot;"})[ch]);
}

async function api(path, options = {}) {
  const response = await fetch(path, {headers: {"Content-Type": "application/json", ...(options.headers || {})}, ...options});
  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    try { detail = (await response.json()).detail || detail; } catch (_) {}
    throw new Error(detail);
  }
  return response.status === 204 ? null : response.json();
}

function setError(message = "") {
  const box = $("#error-box");
  box.textContent = message;
  box.classList.toggle("hidden", !message);
}

function randomSeed() {
  const words = new Uint32Array(1);
  crypto.getRandomValues(words);
  $("#seed").value = words[0];
  return words[0];
}

function requestFromForm() {
  return {
    prompt: $("#prompt").value,
    lyrics: $("#lyrics").value,
    duration_seconds: Number($("#duration").value),
    seed: Number($("#seed").value),
    steps: Number($("#steps").value),
  };
}

function fillForm(item) {
  $("#prompt").value = item.prompt || "";
  $("#lyrics").value = item.lyrics || "";
  $("#duration").value = item.requested_duration_seconds ?? item.duration_seconds ?? 30;
  $("#duration-output").textContent = `${$("#duration").value}s`;
  $("#seed").value = item.seed ?? 42;
  $("#steps").value = item.steps ?? 30;
  window.scrollTo({top: $("#generation-form").offsetTop - 20, behavior: "smooth"});
}

function renderStatus(payload) {
  state.status = payload;
  const model = payload.model;
  const pill = $("#status-pill");
  const labels = {not_downloaded:"Not downloaded", downloading:"Downloading", downloaded:"Downloaded", loading:"Loading", ready:"Ready", generating:"Generating", error:"Error"};
  pill.querySelector("b").textContent = labels[model.state] || model.state;
  pill.className = `status-pill ${model.state === "ready" ? "ready" : ["downloading","loading","generating"].includes(model.state) ? "busy" : model.state === "error" ? "error" : ""}`;
  $("#status-message").textContent = model.error || model.warning || model.message;
  $("#status-message").classList.toggle("error", Boolean(model.error));
  $("#model-path").textContent = model.model_path || "Normal Hugging Face cache (not present)";
  $("#model-path").title = model.model_path || "";
  $("#disk-usage").textContent = model.disk_bytes ? formatBytes(model.disk_bytes) : "~13.5 GB download";
  const available = formatBytes(model.system_memory_available);
  const rss = model.backend_rss ? ` · runtime ${formatBytes(model.backend_rss)}` : "";
  const peak = model.backend_peak_rss ? ` · peak ${formatBytes(model.backend_peak_rss)}` : "";
  $("#memory-usage").textContent = `${available} available${rss}${peak}`;
  const runtime = model.runtime || {};
  $("#runtime-info").textContent = runtime.available ? `mlx-serve ${runtime.version} · MLX ${runtime.mlx_version || "unknown"}` : (runtime.error || "Not found");
  $("#runtime-info").title = runtime.binary || "";

  const progress = $("#model-progress");
  progress.classList.toggle("hidden", !["downloading","loading"].includes(model.state));
  progress.querySelector("div").style.width = `${Math.max(2, (model.progress || 0) * 100)}%`;
  $("#download-model").disabled = ["downloading","loading","ready","generating"].includes(model.state);
  $("#load-model").disabled = !["downloaded","error"].includes(model.state) || !model.model_path;
  $("#unload-model").disabled = !["ready","error"].includes(model.state) || !model.backend_owned;
  $("#generate").disabled = model.state !== "ready" || Boolean(payload.active_generation_id);
}

async function refreshStatus() {
  try { renderStatus(await api("/api/status")); } catch (error) { setError(error.message); }
}

async function modelAction(action) {
  setError();
  try { await api(`/api/model/${action}`, {method: "POST", body: "{}"}); await refreshStatus(); }
  catch (error) { setError(error.message); }
}

function beginElapsed() {
  clearInterval(state.elapsedTimer);
  state.jobStarted = Date.now();
  state.elapsedTimer = setInterval(() => {
    const seconds = Math.floor((Date.now() - state.jobStarted) / 1000);
    $("#job-elapsed").textContent = `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
  }, 250);
}

function updateJob(event) {
  $("#job-status").classList.remove("hidden");
  $("#job-stage").textContent = event.message || event.stage;
  const percent = event.total ? Math.min(100, (event.step / event.total) * 100) : 0;
  $("#job-progress").style.width = `${percent}%`;
  $("#job-detail").textContent = event.total ? `${event.step.toLocaleString()} / ${event.total.toLocaleString()}` : "Working locally…";
}

async function startGeneration(payload = null) {
  setError();
  const request = payload || requestFromForm();
  $("#generate").disabled = true;
  $("#job-status").classList.remove("hidden");
  $("#job-stage").textContent = "Submitting";
  $("#job-progress").style.width = "0";
  beginElapsed();
  try {
    const job = await api("/api/generations", {method: "POST", body: JSON.stringify(request)});
    state.activeJob = job.id;
    if (state.eventSource) state.eventSource.close();
    state.eventSource = new EventSource(`/api/generations/${job.id}/events`);
    state.eventSource.onmessage = async ({data}) => {
      const event = JSON.parse(data);
      updateJob(event);
      if (event.type === "completed") {
        state.eventSource.close(); clearInterval(state.elapsedTimer);
        renderResult(event.result); await refreshHistory(); await refreshStatus();
      } else if (event.type === "error") {
        state.eventSource.close(); clearInterval(state.elapsedTimer);
        setError(event.error || "Generation failed"); await refreshStatus();
      }
    };
    state.eventSource.onerror = () => {
      if (state.eventSource?.readyState === EventSource.CLOSED) return;
      setError("Progress connection was interrupted. Check the terminal log for details.");
    };
  } catch (error) {
    clearInterval(state.elapsedTimer); setError(error.message); await refreshStatus();
  }
}

function renderResult(item) {
  if (!item) return;
  $("#result-empty").classList.add("hidden");
  const content = $("#result-content");
  content.classList.remove("hidden");
  const title = item.prompt.split(/\s+/).slice(0, 8).join(" ");
  content.innerHTML = `
    <h3 class="result-title">${escapeHtml(title)}${item.prompt.split(/\s+/).length > 8 ? "…" : ""}</h3>
    <audio controls preload="metadata" src="${item.audio_url}"></audio>
    <div class="meta"><span>${item.duration_seconds.toFixed(1)}s audio</span><span>seed ${item.seed}</span><span>${item.steps} steps</span><span>${item.sample_rate.toLocaleString()} Hz · ${item.channels === 2 ? "stereo" : `${item.channels} ch`}</span><span>${item.generation_time_seconds.toFixed(1)}s generation</span></div>
    <div class="result-actions">
      <a class="button secondary" href="${item.download_url}">Download WAV</a>
      <button class="button ghost" id="regenerate-result">Regenerate</button>
      <button class="button ghost" id="variation-result">New seed</button>
    </div>`;
  $("#regenerate-result").onclick = () => { fillForm(item); startGeneration(requestFromForm()); };
  $("#variation-result").onclick = () => { fillForm(item); randomSeed(); startGeneration(requestFromForm()); };
}

async function refreshHistory() {
  try {
    const items = await api("/api/generations");
    $("#history-count").textContent = `${items.length} local ${items.length === 1 ? "track" : "tracks"}`;
    const list = $("#history-list");
    if (!items.length) { list.innerHTML = '<p class="empty-state">No local generations yet.</p>'; return; }
    list.innerHTML = items.map(item => `
      <article class="history-item" data-id="${item.id}">
        <div><time>${new Date(item.created_at).toLocaleString()}</time><br><small>seed ${item.seed} · ${item.duration_seconds.toFixed(1)}s</small></div>
        <div class="history-prompt"><p title="${escapeHtml(item.prompt)}">${escapeHtml(item.prompt)}</p><small>${item.steps} diffusion steps</small></div>
        <audio controls preload="none" src="${item.audio_url}"></audio>
        <div class="icon-actions"><button data-action="reuse">Reuse</button><button data-action="delete" aria-label="Delete track">Delete</button></div>
      </article>`).join("");
    for (const article of list.querySelectorAll("article")) {
      const item = items.find(value => value.id === article.dataset.id);
      article.querySelector('[data-action="reuse"]').onclick = () => fillForm(item);
      article.querySelector('[data-action="delete"]').onclick = async () => {
        if (!confirm("Delete this local WAV and its metadata?")) return;
        try { await api(`/api/generations/${item.id}`, {method:"DELETE"}); await refreshHistory(); }
        catch (error) { setError(error.message); }
      };
    }
  } catch (error) { setError(error.message); }
}

document.addEventListener("DOMContentLoaded", async () => {
  $("#duration").addEventListener("input", event => $("#duration-output").textContent = `${event.target.value}s`);
  $("#random-seed").onclick = randomSeed;
  $("#download-model").onclick = () => modelAction("download");
  $("#load-model").onclick = () => modelAction("load");
  $("#unload-model").onclick = () => modelAction("unload");
  $("#generation-form").addEventListener("submit", event => { event.preventDefault(); startGeneration(); });
  $("#example-button").onclick = () => {
    $("#prompt").value = "Genre: cinematic synth-pop. BPM: 108. Key: A minor. Bittersweet and nocturnal, rising from an intimate verse into a luminous, anthemic chorus. Vocals: expressive female alto with soft doubled harmonies. Arrangement: pulsing analog bass, glassy arpeggios, gated drums, electric guitar swells, and a spacious final outro.";
    $("#lyrics").value = "[Verse]\nStreetlights ripple on the rain\nYour voice is riding every train\nI kept the map but lost the way\nUntil the night became the day\n\n[Chorus]\nWe turn the dark into a flame\nA little wild, a little brave\nCall my name across the blue\nEvery road comes back to you\n\n[Outro]\nEvery road comes back to you";
  };
  await Promise.all([refreshStatus(), refreshHistory()]);
  setInterval(refreshStatus, 2500);
});
