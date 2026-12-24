// StoryLLM — Minimal Chat UI + Optional "What I Learned" Drawer

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

let currentMode = "agent";
let chatHistory = [];
let busy = false;
let attnData = null;

const MODE_COPY = {
  agent: "Autonomous <strong>Sandboxed Coding Agent</strong> (<code>Qwen2.5-Coder-3B</code> on Apple MLX) — writes Python code, creates <code>pytest</code> tests, runs them, and self-corrects on errors.",
  lora: "Chatting with <strong>Qwen2.5-0.5B + your LoRA adapter</strong> — fine-tuned locally on Apple M4 to write structured bedtime stories with a Title &amp; Moral.",
  base: "Chatting with <strong>untuned Qwen2.5-0.5B-Instruct</strong> — compare this against <em>My Fine-Tuned</em> to see what LoRA changed.",
  scratch: "Chatting with <strong>your from-scratch StoryGPT</strong> — built with zero black boxes in PyTorch (RMSNorm · RoPE · SwiGLU) and trained on TinyStories.",
  compare: "Side-by-side mode: sends your message to both <strong>Base Qwen</strong> and <strong>Your Fine-Tuned LoRA</strong> at the same time.",
};

const MODE_STARTERS = {
  agent: [
    ["Balanced brackets checker + tests", "Write a Python function is_balanced(s) to check if (), [], {} brackets are balanced, write pytest tests, and verify they pass."],
    ["LRU Cache class + pytest", "Implement a clean LRUCache(capacity) class in Python, write pytest tests for eviction and edge cases, and run pytest."],
    ["Password validator + tests", "Write a Python function validate_password(pw) returning (bool, list[str]) with pytest unit tests and verify all pass."],
    ["Merge intervals + tests", "Write a Python function merge_intervals(intervals) with pytest tests for overlapping and empty cases, and run pytest."],
  ],
  default: [
    ["Write a story about a tiny fox", 'Write a short bedtime story that begins with: "Once upon a time, a tiny fox..."'],
    ["A rainy day discovery", 'Write a short bedtime story that begins with: "One rainy afternoon, Maya discovered a talking..."'],
    ["A little robot in the forest", "Once upon a time, a little robot walked into the forest"],
    ["Sharing the last cookie", 'Write a short bedtime story that begins with: "Leo wanted to share his last cookie..."'],
  ],
};

const MODE_BADGE = {
  agent: ["Coding Agent (Qwen2.5-Coder-3B)", "agent"],
  lora: ["My Fine-Tuned (LoRA)", ""],
  base: ["Base Qwen2.5-0.5B", "base"],
  scratch: ["StoryGPT (From Scratch)", "scratch"],
};

function escapeHtml(s) {
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function formatInline(s) {
  return escapeHtml(s).replace(/`([^`]+)`/g, "<code>$1</code>");
}

function setMode(mode) {
  currentMode = mode;
  $$(".mode-btn").forEach((b) => b.classList.toggle("active", b.dataset.mode === mode));
  const desc = $("#mode-description");
  if (desc) desc.innerHTML = MODE_COPY[mode] || "";
  const grid = $(".starter-grid");
  if (grid) {
    const items = MODE_STARTERS[mode === "agent" ? "agent" : "default"];
    grid.innerHTML = items
      .map(([title, prompt]) => `<button class="starter-card" data-prompt="${escapeHtml(prompt)}">${escapeHtml(title)}</button>`)
      .join("");
    $$(".starter-card").forEach((card) => {
      card.addEventListener("click", () => {
        $("#chat-input").value = card.dataset.prompt;
        sendMessage();
      });
    });
  }
}

$$(".mode-btn").forEach((btn) => {
  btn.addEventListener("click", () => setMode(btn.dataset.mode));
});

// Starter prompt cards
$$(".starter-card").forEach((card) => {
  card.addEventListener("click", () => {
    $("#chat-input").value = card.dataset.prompt;
    sendMessage();
  });
});

// New chat
$("#new-chat-btn").addEventListener("click", () => {
  chatHistory = [];
  const container = $("#chat-container");
  $$(".msg").forEach((el) => el.remove());
  $("#empty-state").classList.remove("hidden");
  $("#chat-input").focus();
});

// Temperature toggle
$("#toggle-temp").addEventListener("click", () => {
  $("#temp-range").classList.toggle("hidden");
});
$("#temp-range").addEventListener("input", () => {
  $("#temp-label").textContent = Number($("#temp-range").value).toFixed(2);
});

// Auto-grow textarea & Enter to send
const input = $("#chat-input");
input.addEventListener("input", () => {
  input.style.height = "auto";
  input.style.height = Math.min(input.scrollHeight, 140) + "px";
});
input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
});

$("#chat-form").addEventListener("submit", (e) => {
  e.preventDefault();
  sendMessage();
});

function scrollToBottom() {
  const scroller = $("#chat-scroll");
  scroller.scrollTop = scroller.scrollHeight;
}

function appendUserBubble(text) {
  $("#empty-state").classList.add("hidden");
  const el = document.createElement("div");
  el.className = "msg msg-user";
  el.innerHTML = `<div class="bubble">${escapeHtml(text)}</div>`;
  $("#chat-container").appendChild(el);
  scrollToBottom();
}

function appendThinking() {
  const el = document.createElement("div");
  el.className = "msg msg-assistant";
  el.innerHTML = `<div class="typing">Thinking locally on Apple M4…</div>`;
  $("#chat-container").appendChild(el);
  scrollToBottom();
  return el;
}

async function sendMessage() {
  const text = input.value.trim();
  if (!text || busy) return;
  busy = true;
  $("#send-btn").disabled = true;
  input.value = "";
  input.style.height = "auto";

  appendUserBubble(text);
  const placeholder = appendThinking();

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        mode: currentMode,
        message: text,
        history: chatHistory,
        temperature: Number($("#temp-range").value),
        max_tokens: currentMode === "scratch" ? 120 : 320,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Request failed");

    if (data.mode === "agent") {
      const [label, cls] = MODE_BADGE.agent;
      const testPill = data.tests_passed
        ? `<span class="pass-pill">pytest passed</span>`
        : `<span class="fail-pill">check steps</span>`;
      const stepsHtml = (data.steps || [])
        .map((s) => {
          const out = s.observation?.output || s.observation?.error || (s.observation?.path ? `wrote ${s.observation.path}` : "");
          return `
            <div class="agent-step">
              <div class="agent-step-head">[${s.step}] <strong>${escapeHtml(s.tool)}</strong> ${s.ok ? "✓" : "✗"} — ${formatInline(s.thought || "")}</div>
              ${out ? `<div class="agent-step-out">${escapeHtml(out)}</div>` : ""}
            </div>`;
        })
        .join("");
      const filesHtml = (data.files || [])
        .map(
          (f) => `
          <div class="agent-file">
            <div class="agent-file-name">${escapeHtml(f.path)}</div>
            <pre><code>${escapeHtml(f.content)}</code></pre>
          </div>`
        )
        .join("");
      placeholder.innerHTML = `
        <div class="msg-meta">
          <span class="msg-badge ${cls}">${label}</span>
          ${testPill}
          <span>${data.elapsed}s</span>
        </div>
        <div class="bubble">${formatInline(data.reply)}</div>
        <details class="agent-details">
          <summary>Agent Steps (${(data.steps || []).length})</summary>
          ${stepsHtml}
        </details>
        ${filesHtml ? `<div class="agent-files">${filesHtml}</div>` : ""}`;
    } else if (data.mode === "compare") {
      const metaLabel = data.recorded
        ? escapeHtml(data.note || "Recorded Apple M4 MLX output")
        : `${data.elapsed}s`;
      placeholder.innerHTML = `
        <div class="msg-meta">
          <span class="msg-badge">${data.recorded ? "M4 MLX Snapshot" : "Side-by-Side"}</span>
          <span>${metaLabel}</span>
        </div>
        <div class="compare-grid">
          <div class="compare-box"><div class="compare-box-label">Base Qwen2.5-0.5B</div><div class="compare-text">${escapeHtml(data.base_reply)}</div></div>
          <div class="compare-box lora"><div class="compare-box-label">My Fine-Tuned (LoRA)</div><div class="compare-text">${escapeHtml(data.lora_reply)}</div></div>
        </div>`;
    } else {
      const [label, cls] = MODE_BADGE[data.mode] || ["Model", ""];
      const metaLabel = data.recorded
        ? escapeHtml(data.note || "Recorded Apple M4 MLX output")
        : `${data.elapsed}s`;
      placeholder.innerHTML = `
        <div class="msg-meta">
          <span class="msg-badge ${cls}">${label}</span>
          <span>${metaLabel}</span>
        </div>
        <div class="bubble">${escapeHtml(data.reply)}</div>`;
      chatHistory.push({ role: "user", content: text });
      chatHistory.push({ role: "assistant", content: data.reply });
    }
  } catch (err) {
    placeholder.innerHTML = `<div class="error-bubble">${escapeHtml(err.message)}</div>`;
  } finally {
    busy = false;
    $("#send-btn").disabled = false;
    scrollToBottom();
    input.focus();
  }
}

// ---------- Slide-over "What I Learned" Drawer ----------
function openDrawer() {
  $("#drawer-backdrop").classList.remove("hidden");
  $("#learn-drawer").classList.remove("hidden");
  setMode(currentMode);
loadStatus();
}
function closeDrawer() {
  $("#drawer-backdrop").classList.add("hidden");
  $("#learn-drawer").classList.add("hidden");
}
$("#learn-btn").addEventListener("click", openDrawer);
$("#close-drawer-btn").addEventListener("click", closeDrawer);
$("#drawer-backdrop").addEventListener("click", closeDrawer);

$$(".dtab").forEach((btn) => {
  btn.addEventListener("click", () => {
    $$(".dtab").forEach((b) => b.classList.remove("active"));
    $$(".dpanel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    const target = btn.dataset.dtab;
    $(`#dpanel-${target}`).classList.add("active");
    if (target === "training") loadMetrics();
    if (target === "attention" && !attnData) runAttention();
    if (target === "tokens") runTokenize();
  });
});

async function loadStatus() {
  try {
    const res = await fetch("/api/status");
    const s = await res.json();
    const p = s.scratch_params ? `${(s.scratch_params / 1e6).toFixed(2)}M params` : "not trained";
    $("#scratch-stats").textContent = s.scratch_ready
      ? `Run: ${s.active_run} · ${p} · val loss ${s.scratch_val_loss} · PPL ${s.scratch_ppl}`
      : "No checkpoint yet.";
    $("#lora-stats").textContent = s.lora_ready
      ? `Live on M4 · rank r=${s.lora_rank} · ${s.lora_layers} layers · ${s.lora_iters} iters`
      : s.comparison_ready
        ? `Recorded M4 MLX snapshots · rank r=${s.lora_rank} · ${s.lora_layers} layers`
        : "Adapter not trained yet.";
    $("#status-line").textContent = s.lora_ready
      ? `Local on Apple M4 · LoRA live · StoryGPT (${s.active_run || "none"}) live`
      : `Cloud CPU · StoryGPT (${s.active_run || "none"}) live · LoRA snapshots ready`;

    // On cloud CPU (where Apple MLX isn't available), default to live From Scratch GPT
    if (!s.lora_ready && currentMode === "lora") {
      setMode("scratch");
    }
  } catch (e) {
    $("#status-line").textContent = "Server unreachable";
  }
}

async function loadMetrics() {
  try {
    const res = await fetch("/api/metrics");
    if (!res.ok) return;
    const data = await res.json();
    const history = data.history || [];
    if (history.length > 0) {
      const W = 400, H = 190, padL = 36, padR = 12, padT = 12, padB = 26;
      const maxStep = Math.max(...history.map((d) => d.step), 1);
      const vals = history.flatMap((d) => [d.train_loss, d.val_loss]);
      const minY = Math.max(0, Math.floor((Math.min(...vals) - 0.2) * 10) / 10);
      const maxY = Math.ceil((Math.max(...vals) + 0.2) * 10) / 10;
      const sx = (s) => padL + (s / maxStep) * (W - padL - padR);
      const sy = (v) => padT + (1 - (v - minY) / Math.max(0.01, maxY - minY)) * (H - padT - padB);
      const pathOf = (k) =>
        history.map((d, i) => `${i === 0 ? "M" : "L"}${sx(d.step).toFixed(1)},${sy(d[k]).toFixed(1)}`).join(" ");
      $("#drawer-loss-chart").innerHTML = `
        <svg viewBox="0 0 ${W} ${H}">
          <path d="${pathOf("train_loss")}" fill="none" stroke="#3ed6c4" stroke-width="2.2" />
          <path d="${pathOf("val_loss")}" fill="none" stroke="#f5a65b" stroke-width="2.2" />
          <text x="${padL}" y="${H - 6}" fill="#8f9bb0" font-size="10" font-family="monospace">step 0 (${history[0].val_loss})</text>
          <text x="${W - padR}" y="${H - 6}" text-anchor="end" fill="#8f9bb0" font-size="10" font-family="monospace">step ${maxStep} (${history[history.length - 1].val_loss})</text>
        </svg>`;
    }
    const samples = (data.samples || []).slice(-3);
    $("#drawer-samples").innerHTML = samples
      .map((s) => `<div class="mini-sample"><strong>STEP ${s.step}</strong>${escapeHtml(s.text)}</div>`)
      .join("");
  } catch (e) {
    $("#drawer-loss-chart").textContent = "Metrics unavailable.";
  }
}

function renderHeatmap() {
  if (!attnData) return;
  const layer = attnData.layers[Number($("#attn-layer").value)];
  const hVal = $("#attn-head").value;
  const toks = attnData.tokens;
  const n = toks.length;
  const matrix =
    hVal === "avg"
      ? Array.from({ length: n }, (_, r) =>
          Array.from({ length: n }, (_, c) => {
            let s = 0;
            for (let h = 0; h < layer.heads.length; h++) s += layer.heads[h][r][c];
            return s / layer.heads.length;
          })
        )
      : layer.heads[Number(hVal)];

  let html = `<div class="hm-grid" style="grid-template-columns:56px repeat(${n},22px)"><div></div>`;
  for (let c = 0; c < n; c++) html += `<div class="hm-lbl hm-top">${escapeHtml(toks[c].text.replace(/\s/g, "·"))}</div>`;
  for (let r = 0; r < n; r++) {
    html += `<div class="hm-lbl">${escapeHtml(toks[r].text.replace(/\s/g, "·"))}</div>`;
    for (let c = 0; c < n; c++) {
      const w = matrix[r][c];
      const bg = c > r ? "rgba(255,255,255,0.03)" : `rgba(62,214,196,${Math.min(1, 0.08 + w * 0.95).toFixed(2)})`;
      html += `<div class="hm-cell" style="background:${bg}" data-r="${r}" data-c="${c}" data-w="${w.toFixed(2)}"></div>`;
    }
  }
  html += `</div>`;
  $("#drawer-heatmap").innerHTML = html;
  $$(".hm-cell").forEach((cell) => {
    cell.addEventListener("mouseenter", () => {
      $("#attn-readout").textContent = `"${toks[cell.dataset.r].text}" → "${toks[cell.dataset.c].text}" : ${cell.dataset.w}`;
    });
  });
}

async function runAttention() {
  const res = await fetch("/api/attention", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text: $("#attn-input").value }),
  });
  if (!res.ok) return;
  attnData = await res.json();
  $("#attn-layer").innerHTML = Array.from(
    { length: attnData.n_layers },
    (_, i) => `<option value="${i}" ${i === attnData.n_layers - 1 ? "selected" : ""}>Layer ${i}</option>`
  ).join("");
  $("#attn-head").innerHTML =
    `<option value="avg">Avg heads</option>` +
    Array.from({ length: attnData.n_heads }, (_, i) => `<option value="${i}">Head ${i}</option>`).join("");
  renderHeatmap();
}
$("#attn-run-btn").addEventListener("click", runAttention);
$("#attn-layer").addEventListener("change", renderHeatmap);
$("#attn-head").addEventListener("change", renderHeatmap);

const PAL = [
  "rgba(62,214,196,0.22)",
  "rgba(59,130,246,0.24)",
  "rgba(245,166,91,0.24)",
  "rgba(167,139,250,0.24)",
];
let tokDebounce = null;
async function runTokenize() {
  const res = await fetch("/api/tokenize", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text: $("#tok-input").value }),
  });
  if (!res.ok) return;
  const d = await res.json();
  $("#tok-stats").textContent = `${d.token_count} tokens · ${d.chars_per_token} chars/token · vocab ${d.vocab_size}`;
  $("#tok-grid").innerHTML = d.tokens
    .map(
      (t, i) =>
        `<span class="tok-chip" style="background:${PAL[i % PAL.length]}"><span>${escapeHtml(t.text === " " ? "·" : t.text)}</span><small>${t.id}</small></span>`
    )
    .join("");
}
$("#tok-input").addEventListener("input", () => {
  clearTimeout(tokDebounce);
  tokDebounce = setTimeout(runTokenize, 180);
});

setMode(currentMode);
loadStatus();
