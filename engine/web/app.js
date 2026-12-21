(() => {
  "use strict";

  const $ = (sel) => document.querySelector(sel);
  const esc = (value) => String(value ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
  const num = (v, digits = 1) => {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "-";
    return Number(v).toFixed(digits);
  };
  const nowMs = () => performance.now();

  // ---- 主题 ----
  const themeBtn = $("#theme-toggle");
  const storedTheme = localStorage.getItem("llmgo-theme");
  if (storedTheme === "light" || storedTheme === "dark") {
    document.documentElement.setAttribute("data-theme", storedTheme);
  }
  themeBtn.addEventListener("click", () => {
    const current = document.documentElement.getAttribute("data-theme");
    const prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
    const next = current ? (current === "dark" ? "light" : "dark") : (prefersDark ? "light" : "dark");
    document.documentElement.setAttribute("data-theme", next);
    localStorage.setItem("llmgo-theme", next);
  });

  // ---- 页签 ----
  let activeTab = "chat";
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeTab = btn.dataset.tab;
      document.querySelectorAll(".tab").forEach((b) => {
        const on = b.dataset.tab === activeTab;
        b.classList.toggle("active", on);
        b.setAttribute("aria-selected", on ? "true" : "false");
      });
      document.querySelectorAll(".panel").forEach((p) => {
        const on = p.id === `panel-${activeTab}`;
        p.hidden = !on;
        p.classList.toggle("active", on);
      });
      if (activeTab === "metrics") refreshMetrics();
    });
  });

  // ---- 顶部状态与实时指标 ----
  let lastMetrics = null;
  let lastMetricsAt = 0;

  async function refreshMetrics() {
    try {
      const resp = await fetch("/metrics", { cache: "no-store" });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      lastMetrics = data;
      lastMetricsAt = Date.now();
      setStatus("ok", "引擎在线");
      renderHeader(data);
      if (activeTab === "metrics") renderMetrics(data);
    } catch (err) {
      setStatus("down", "连接失败");
      if (activeTab === "metrics") {
        $("#metrics-stats").innerHTML = `<p class="muted">无法获取 /metrics：${esc(err.message)}</p>`;
      }
    }
  }

  function setStatus(state, text) {
    const pill = $("#status-pill");
    pill.dataset.state = state;
    $("#status-text").textContent = text;
  }

  function renderHeader(m) {
    const engine = m.engine || {};
    const budget = m.budget || {};
    const cache = m.prefix_cache;
    const cacheText = cache ? cache.policy : "off";
    $("#subtitle").textContent =
      `模型 ${engine.model || "-"} · profile=${engine.profile || "-"} · ` +
      `schedule=${budget.schedule || "-"} · ` +
      `chunk=${budget.chunk_cap ?? "-"}/budget=${budget.prefill_budget ?? "-"} · ` +
      `prefix_cache=${cacheText} · attention=${engine.prefix_attention || "-"}`;
  }

  const statTile = (label, value, hint = "") =>
    `<div class="stat-tile"><div class="label">${esc(label)}</div>` +
    `<div class="value">${esc(value)}</div>${hint ? `<div class="hint">${esc(hint)}</div>` : ""}</div>`;

  function renderMetrics(m) {
    const queue = m.queue || {};
    const kv = m.kv || {};
    const reqs = m.requests || {};
    const steps = m.steps || {};
    const lat = m.latency || {};
    const tp = m.throughput || {};
    const tiles = [
      statTile("等待队列", queue.waiting ?? 0, `prefilling ${queue.prefilling ?? 0}`),
      statTile("运行中 Decode", queue.running ?? 0, `batch ${queue.prefilling ?? 0} prefill`),
      statTile("完成 / 中止", `${reqs.finished ?? 0} / ${reqs.aborted ?? 0}`,
        `kv_exhausted ${reqs.kv_exhausted ?? 0}`),
      statTile("输出吞吐", `${num(tp.output_tokens_per_sec, 1)} tok/s`,
        `${num(tp.requests_per_sec, 2)} req/s`),
      statTile("TTFT P50 / P95", `${num((lat.ttft_p50 || 0) * 1000, 1)} / ${num((lat.ttft_p95 || 0) * 1000, 1)} ms`,
        `P99 ${num((lat.ttft_p99 || 0) * 1000, 1)} ms`),
      statTile("ITL P50 / P95", `${num((lat.itl_p50 || 0) * 1000, 1)} / ${num((lat.itl_p95 || 0) * 1000, 1)} ms`,
        `P99 ${num((lat.itl_p99 || 0) * 1000, 1)} ms`),
      statTile("Prefill chunks", steps.prefill_chunks ?? 0, `prefill tokens ${steps.prefill_tokens ?? 0}`),
      statTile("Decode steps", steps.decode ?? 0, `prefill steps ${steps.prefill ?? 0}`),
    ];
    $("#metrics-stats").innerHTML = tiles.join("");

    const total = Math.max(1, kv.total_pages || 1);
    const free = kv.free_pages || 0;
    const evict = kv.evictable_pages || 0;
    const pinned = Math.max(0, total - free - evict);
    const reserved = kv.reserved_pages || 0;
    const meter = (label, value, cls = "") => {
      const pct = Math.min(100, (value / total) * 100);
      return `<div class="meter"><div class="meter-head"><span>${esc(label)}</span>` +
        `<strong>${value} / ${total} 页</strong></div>` +
        `<div class="meter-track"><div class="meter-fill ${cls}" style="width:${pct.toFixed(2)}%"></div></div></div>`;
    };
    $("#kv-meters").innerHTML =
      meter("空闲 free", free) +
      meter("可淘汰 evictable（缓存）", evict, "good") +
      meter("请求占用 pinned", pinned) +
      `<div class="meter-legend"><span><i class="legend-dot"></i>free</span>` +
      `<span><i class="legend-dot cache"></i>evictable</span>` +
      `<span><i class="legend-dot reserved"></i>未分配预留 ${reserved} 页</span></div>`;
    $("#kv-table").innerHTML = `<thead><tr><th>字段</th><th>值</th></tr></thead><tbody>` +
      Object.entries(kv).map(([k, v]) => `<tr><td>${esc(k)}</td><td>${esc(v)}</td></tr>`).join("") +
      `</tbody>`;

    const cache = m.prefix_cache;
    if (!cache) {
      $("#cache-stats").innerHTML = `<p class="muted">前缀缓存未启用（启动时加 --prefix-cache lru）。</p>`;
    } else {
      const entries = [
        ["policy", cache.policy], ["resident_pages", cache.resident_pages],
        ["evictable_pages", cache.evictable_pages], ["lookups", cache.lookups],
        ["hit_pages", cache.hit_pages], ["reused_tokens", cache.reused_tokens],
        ["publishes", cache.publishes], ["evictions", cache.evictions],
      ];
      $("#cache-stats").innerHTML = `<table class="data-table"><tbody>` +
        entries.map(([k, v]) => `<tr><td>${esc(k)}</td><td>${esc(v)}</td></tr>`).join("") +
        `</tbody></table>`;
    }

    const latRows = [
      ["ttft_p50", (lat.ttft_p50 || 0) * 1000], ["ttft_p95", (lat.ttft_p95 || 0) * 1000],
      ["ttft_p99", (lat.ttft_p99 || 0) * 1000], ["itl_p50", (lat.itl_p50 || 0) * 1000],
      ["itl_p95", (lat.itl_p95 || 0) * 1000], ["itl_p99", (lat.itl_p99 || 0) * 1000],
      ["e2e_p95", (lat.e2e_p95 || 0) * 1000],
    ];
    $("#latency-table").innerHTML = `<thead><tr><th>指标</th><th>值 (ms)</th></tr></thead><tbody>` +
      latRows.map(([k, v]) => `<tr><td>${esc(k)}</td><td>${num(v, 2)}</td></tr>`).join("") +
      `</tbody>`;
  }

  // ---- 对话 ----
  let chatBusy = false;

  function appendMessage(role, text = "") {
    const empty = $("#chat-empty");
    if (empty) empty.remove();
    const log = $("#chat-log");
    const el = document.createElement("div");
    el.className = `msg ${role}`;
    const body = document.createElement("div");
    body.className = "msg-body";
    body.textContent = text;
    const meta = document.createElement("span");
    meta.className = "meta";
    el.append(body, meta);
    log.append(el);
    log.scrollTop = log.scrollHeight;
    return { el, body, meta };
  }

  function updateChatStats({ ttft, tokens, itl }) {
    $("#chat-ttft").textContent = ttft == null ? "-" : `${num(ttft, 1)} ms`;
    $("#chat-tokens").textContent = tokens == null ? "-" : String(tokens);
    $("#chat-tps").textContent = tokens ? `${num(tokens / (performance.now() / 1000), 1)}` : "-";
    $("#chat-itl").textContent = itl == null ? "-" : `${num(itl, 1)} ms`;
  }

  $("#chat-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    if (chatBusy) return;
    const promptEl = $("#chat-prompt");
    const prompt = promptEl.value.trim();
    if (!prompt) return;
    const maxTokens = Math.max(1, Math.min(4096, Number($("#chat-max-tokens").value) || 128));
    const temperature = Number($("#chat-temperature").value) || 0;
    const domain = $("#chat-domain").value.trim();
    appendMessage("user", prompt);
    promptEl.value = "";
    chatBusy = true;
    $("#chat-send").disabled = true;
    const assistant = appendMessage("assistant", "");
    const tStart = nowMs();
    const chunkTimes = [];
    let fullText = "";
    let usageTokens = 0;
    let firstAt = null;
    let tokenFrames = 0;
    let errorText = "";

    try {
      const headers = { "Content-Type": "application/json" };
      if (domain) headers["X-Cache-Domain"] = domain;
      const resp = await fetch("/v1/chat/completions", {
        method: "POST",
        headers,
        body: JSON.stringify({
          messages: [{ role: "user", content: prompt }],
          max_tokens: maxTokens,
          temperature,
          stream: true,
        }),
      });
      if (!resp.ok) {
        const text = await resp.text();
        throw new Error(`HTTP ${resp.status}: ${text.slice(0, 300)}`);
      }
      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let done = false;
      while (!done) {
        const { value, done: streamDone } = await reader.read();
        if (streamDone) break;
        buffer += decoder.decode(value, { stream: true });
        let idx;
        while ((idx = buffer.indexOf("\n\n")) >= 0) {
          const frame = buffer.slice(0, idx);
          buffer = buffer.slice(idx + 2);
          for (const rawLine of frame.split("\n")) {
            const line = rawLine.trim();
            if (!line.startsWith("data: ")) continue;
            const data = line.slice(6);
            if (data === "[DONE]") { done = true; continue; }
            let obj;
            try { obj = JSON.parse(data); } catch { continue; }
            const choice = (obj.choices || [])[0] || {};
            const delta = choice.delta && typeof choice.delta.content === "string"
              ? choice.delta.content : (choice.text || "");
            if (obj.usage && obj.usage.completion_tokens) {
              usageTokens = Number(obj.usage.completion_tokens) || usageTokens;
            }
            if (delta) {
              const t = nowMs();
              if (firstAt === null) firstAt = t;
              chunkTimes.push(t);
              tokenFrames += 1;
              fullText += delta;
              assistant.body.textContent = fullText;
              assistant.el.parentElement.scrollTop = assistant.el.parentElement.scrollHeight;
              let itl = null;
              if (chunkTimes.length >= 2) {
                itl = (chunkTimes[chunkTimes.length - 1] - chunkTimes[chunkTimes.length - 2]);
              }
              updateChatStats({
                ttft: firstAt ? firstAt - tStart : null,
                tokens: usageTokens || tokenFrames,
                itl,
              });
            }
            if (choice.finish_reason) {
              assistant.meta.textContent = `finish=${choice.finish_reason}`;
            }
          }
          if (done) break;
        }
      }
      const tokens = usageTokens || tokenFrames;
      const decodeMs = chunkTimes.length >= 2 ? chunkTimes[chunkTimes.length - 1] - chunkTimes[0] : 0;
      const avgItl = chunkTimes.length >= 2 ? decodeMs / (chunkTimes.length - 1) : null;
      const ttft = firstAt !== null ? firstAt - tStart : null;
      assistant.meta.textContent =
        `TTFT ${ttft == null ? "-" : num(ttft, 1) + " ms"} · tokens ${tokens}` +
        (avgItl !== null ? ` · 平均 ITL ${num(avgItl, 1)} ms` : "") +
        (assistant.meta.textContent ? ` · ${assistant.meta.textContent}` : "");
      $("#chat-ttft").textContent = ttft == null ? "-" : `${num(ttft, 1)} ms`;
      $("#chat-tokens").textContent = String(tokens);
      $("#chat-tps").textContent = decodeMs > 0 ? `${num((Math.max(0, chunkTimes.length - 1)) / (decodeMs / 1000), 1)}` : "-";
      $("#chat-itl").textContent = avgItl == null ? "-" : `${num(avgItl, 1)} ms`;
    } catch (err) {
      errorText = err.message || String(err);
      const errEl = appendMessage("error", `请求失败：${errorText}`);
      errEl.meta.textContent = "";
    } finally {
      chatBusy = false;
      $("#chat-send").disabled = false;
      promptEl.focus();
    }
  });

  // ---- 压测 ----
  let lastBench = null;

  function renderBars(items) {
    const max = Math.max(1, ...items.map((it) => Number(it.value) || 0));
    return items.map((it) => {
      const value = Number(it.value) || 0;
      const width = Math.min(100, (value / max) * 100);
      return `<div class="bar-row" title="${esc(it.label)}: ${num(value, 2)} ms">` +
        `<span class="bar-label">${esc(it.label)}</span>` +
        `<div class="bar-track"><div class="bar-fill" style="width:${width.toFixed(2)}%"></div></div>` +
        `<span class="bar-value">${num(value, 2)}</span></div>`;
    }).join("");
  }

  function renderBench(res) {
    lastBench = res;
    const req = res.requests || {};
    const lat = res.latency || {};
    const tp = res.throughput || {};
    const cfg = res.config || {};
    $("#bench-result").hidden = false;
    $("#bench-stats").innerHTML = [
      statTile("耗时", `${num(res.wall_sec, 2)} s`, `并发 ${cfg.concurrency ?? "-"}`),
      statTile("请求 ok / total", `${req.ok ?? 0} / ${req.total ?? 0}`, `failed ${req.failed ?? 0}`),
      statTile("达标 goodput", `${num(tp.goodput_req_per_sec, 2)} req/s`, `good ${req.good ?? 0}`),
      statTile("请求吞吐", `${num(tp.req_per_sec, 2)} req/s`),
      statTile("输出吞吐", `${num(tp.output_tokens_per_sec, 1)} tok/s`, `tokens ${tp.output_tokens ?? 0}`),
      statTile("TTFT P50 / P95", `${num(lat.ttft_p50_ms, 1)} / ${num(lat.ttft_p95_ms, 1)} ms`,
        `P99 ${num(lat.ttft_p99_ms, 1)} ms`),
      statTile("ITL P50 / P95", `${num(lat.itl_p50_ms, 1)} / ${num(lat.itl_p95_ms, 1)} ms`,
        `P99 ${num(lat.itl_p99_ms, 1)} ms`),
      statTile("E2E P50 / P95", `${num(lat.e2e_p50_ms, 1)} / ${num(lat.e2e_p95_ms, 1)} ms`,
        `SLO TTFT≤${cfg.ttft_slo_ms} / ITL≤${cfg.itl_slo_ms} ms`),
    ].join("");

    const bars = [
      { label: "TTFT P50", value: lat.ttft_p50_ms },
      { label: "TTFT P95", value: lat.ttft_p95_ms },
      { label: "TTFT P99", value: lat.ttft_p99_ms },
      { label: "ITL P50", value: lat.itl_p50_ms },
      { label: "ITL P95", value: lat.itl_p95_ms },
      { label: "ITL P99", value: lat.itl_p99_ms },
      { label: "E2E P50", value: lat.e2e_p50_ms },
      { label: "E2E P95", value: lat.e2e_p95_ms },
    ];
    $("#bench-bars").innerHTML = `<div class="bar-group-title">ms</div>` + renderBars(bars);
    $("#bench-latency-table").innerHTML = `<thead><tr><th>指标</th><th>值 (ms)</th></tr></thead><tbody>` +
      bars.map((b) => `<tr><td>${esc(b.label)}</td><td>${num(b.value, 2)}</td></tr>`).join("") + `</tbody>`;

    const records = res.records || [];
    $("#bench-records").innerHTML =
      `<thead><tr><th>#</th><th>ok</th><th>prompt≈tok</th><th>TTFT ms</th><th>tokens</th>` +
      `<th>chunks</th><th>ITL mean ms</th><th>ITL p99 ms</th><th>E2E ms</th><th>error</th></tr></thead><tbody>` +
      records.map((r) => `<tr>` +
        `<td>${r.idx}</td><td>${r.ok ? "ok" : "FAIL"}</td>` +
        `<td>${r.prompt_tokens_estimate}</td><td>${num(r.ttft_ms, 2)}</td>` +
        `<td>${r.tokens}</td><td>${r.chunks}</td><td>${num(r.itl_mean_ms, 2)}</td>` +
        `<td>${num(r.itl_p99_ms, 2)}</td><td>${num(r.e2e_ms, 2)}</td>` +
        `<td class="${r.error ? "err" : ""}">${esc(r.error)}</td></tr>`).join("") +
      `</tbody>`;
    $("#bench-download").disabled = false;
  }

  function collectBenchConfig() {
    const lens = $("#bench-lens").value.split(",").map((x) => Number(x.trim())).filter((x) => Number.isFinite(x) && x > 0);
    if (!lens.length) throw new Error("prompt 长度列表不能为空");
    return {
      num_requests: Number($("#bench-requests").value) || 16,
      concurrency: Number($("#bench-concurrency").value) || 4,
      prompt_lens: lens,
      max_tokens: Number($("#bench-max-tokens").value) || 64,
      temperature: Number($("#bench-temperature").value) || 0,
      ttft_slo_ms: Number($("#bench-ttft-slo").value) || 500,
      itl_slo_ms: Number($("#bench-itl-slo").value) || 50,
      domain: $("#bench-domain").value.trim() || "default",
    };
  }

  $("#bench-run").addEventListener("click", async () => {
    const btn = $("#bench-run");
    const status = $("#bench-status");
    let cfg;
    try {
      cfg = collectBenchConfig();
    } catch (err) {
      status.textContent = err.message;
      return;
    }
    btn.disabled = true;
    status.textContent = "压测运行中…";
    try {
      const resp = await fetch("/api/bench", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(cfg),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
      renderBench(data);
      status.textContent = `完成：${data.requests.ok}/${data.requests.total} 请求成功，耗时 ${num(data.wall_sec, 2)}s`;
    } catch (err) {
      status.textContent = `压测失败：${err.message}`;
    } finally {
      btn.disabled = false;
    }
  });

  $("#bench-download").addEventListener("click", () => {
    if (!lastBench) return;
    const blob = new Blob([JSON.stringify(lastBench, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `llmgo-bench-${new Date().toISOString().replace(/[:.]/g, "-")}.json`;
    a.click();
    URL.revokeObjectURL(url);
  });

  // ---- 指标操作 ----
  $("#metrics-refresh").addEventListener("click", refreshMetrics);
  $("#cache-clear").addEventListener("click", async () => {
    const btn = $("#cache-clear");
    btn.disabled = true;
    try {
      const resp = await fetch("/api/cache/clear", { method: "POST" });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
      btn.textContent = `已清空 ${data.cleared_pages ?? 0} 页`;
      setTimeout(() => { btn.textContent = "清空前缀缓存"; btn.disabled = false; }, 1200);
      refreshMetrics();
    } catch (err) {
      btn.textContent = "清空失败";
      setTimeout(() => { btn.textContent = "清空前缀缓存"; btn.disabled = false; }, 1200);
    }
  });

  // 页面加载后开始轮询
  refreshMetrics();
  setInterval(() => {
    // 只在页面可见时轮询，避免后台标签页持续请求
    if (!document.hidden) refreshMetrics();
  }, 1500);
})();
