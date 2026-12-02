/* Live dashboard: polls /api/metrics and renders vanilla-canvas charts. */
(function () {
  const $ = (id) => document.getElementById(id);

  /* ------------------------------------------------------------ tiny charts */
  function setupCanvas(canvas) {
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    canvas.width = rect.width * dpr;
    canvas.height = rect.height * dpr;
    const ctx = canvas.getContext("2d");
    ctx.scale(dpr, dpr);
    return { ctx, w: rect.width, h: rect.height };
  }

  function lineChart(canvas, series, opts = {}) {
    const { ctx, w, h } = setupCanvas(canvas);
    ctx.clearRect(0, 0, w, h);
    const pad = { l: 34, r: 8, t: 10, b: 18 };
    const all = series.flatMap((s) => s.data);
    const max = Math.max(opts.max ?? 0, ...all, 1e-9) * 1.15;
    const min = opts.min ?? 0;
    const n = Math.max(...series.map((s) => s.data.length), 1);
    const x = (i) => pad.l + ((w - pad.l - pad.r) * i) / Math.max(n - 1, 1);
    const y = (v) => pad.t + (h - pad.t - pad.b) * (1 - (v - min) / (max - min));

    // gridlines
    ctx.strokeStyle = "#2a3550";
    ctx.fillStyle = "#93a0b8";
    ctx.font = "10px sans-serif";
    for (let g = 0; g <= 3; g++) {
      const v = min + ((max - min) * g) / 3;
      ctx.beginPath();
      ctx.moveTo(pad.l, y(v));
      ctx.lineTo(w - pad.r, y(v));
      ctx.stroke();
      ctx.fillText(v >= 100 ? Math.round(v) : v.toFixed(1), 2, y(v) + 3);
    }
    if (opts.threshold != null) {
      ctx.strokeStyle = "#e7523f";
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.moveTo(pad.l, y(opts.threshold));
      ctx.lineTo(w - pad.r, y(opts.threshold));
      ctx.stroke();
      ctx.setLineDash([]);
    }
    for (const s of series) {
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      s.data.forEach((v, i) => (i ? ctx.lineTo(x(i), y(v)) : ctx.moveTo(x(i), y(v))));
      ctx.stroke();
    }
  }

  function barChart(canvas, labels, series) {
    const { ctx, w, h } = setupCanvas(canvas);
    ctx.clearRect(0, 0, w, h);
    const pad = { l: 34, r: 8, t: 10, b: 22 };
    const max = Math.max(...series.flatMap((s) => s.data), 1e-9) * 1.2;
    const groupW = (w - pad.l - pad.r) / labels.length;
    const barW = Math.min(28, (groupW * 0.7) / series.length);
    ctx.fillStyle = "#93a0b8";
    ctx.font = "10px sans-serif";
    for (let g = 0; g <= 3; g++) {
      const v = (max * g) / 3;
      const yy = pad.t + (h - pad.t - pad.b) * (1 - v / max);
      ctx.fillText(v >= 100 ? Math.round(v) : v.toFixed(1), 2, yy + 3);
      ctx.strokeStyle = "#2a3550";
      ctx.beginPath();
      ctx.moveTo(pad.l, yy);
      ctx.lineTo(w - pad.r, yy);
      ctx.stroke();
    }
    labels.forEach((lab, i) => {
      const gx = pad.l + groupW * i + (groupW - barW * series.length) / 2;
      series.forEach((s, j) => {
        const bh = ((h - pad.t - pad.b) * s.data[i]) / max;
        ctx.fillStyle = s.color;
        ctx.fillRect(gx + barW * j, h - pad.b - bh, barW - 3, bh);
      });
      ctx.fillStyle = "#e8edf7";
      ctx.fillText(lab, gx - 2, h - 6);
    });
  }

  /* ------------------------------------------------------------ rendering */
  function fmtTime(t) {
    return new Date(t * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  }

  function render(m) {
    $("st-requests").textContent = m.requests_total.toLocaleString();
    $("st-uptime").textContent = `Up ${Math.round(m.uptime_seconds / 60)} min · ${m.errors} error${m.errors === 1 ? "" : "s"}`;
    $("st-latency").textContent = `${m.latency_ms.p50} / ${m.latency_ms.p95} ms`;
    $("st-latency-mean").textContent = `Mean: ${m.latency_ms.mean} ms · p99: ${m.latency_ms.p99} ms`;
    $("st-cache").textContent = `${(m.cache.hit_rate * 100).toFixed(1)}%`;
    $("st-cache-size").textContent = `${m.cache.hits} hits / ${m.cache.misses} misses · ${m.cache.size} cached`;
    $("st-drift").textContent = m.drift.score.toFixed(4);
    $("st-drift-state").textContent = m.drift.drifted
      ? `Above threshold (${m.drift.threshold}) — retraining recommended`
      : `Below threshold (${m.drift.threshold}) · window: ${m.drift.window_tokens} tokens`;
    $("st-drift").style.color = m.drift.drifted ? "var(--bad)" : "var(--good)";

    const active = Object.entries(m.models).find(([, v]) => v.role === "active");
    const cand = Object.entries(m.models).find(([, v]) => v.role === "candidate");
    $("st-model").textContent = active ? active[0] : "—";
    $("st-candidate").textContent = cand ? `Candidate: ${cand[0]}` : "No candidate";
    $("st-exp").textContent = m.experiment.mode === "ab" ? "A/B" : m.experiment.mode.charAt(0).toUpperCase() + m.experiment.mode.slice(1);
    $("st-exp-sub").textContent =
      (m.experiment.candidate_version != null
        ? `${Math.round(m.experiment.candidate_traffic * 100)}% → ${m.experiment.candidate_version}`
        : "No candidate version") +
      (m.shadow.top1_agreement != null
        ? ` · shadow top-1 agreement: ${(m.shadow.top1_agreement * 100).toFixed(0)}%`
        : "");

    // charts
    const rt = m.requests_timeline.slice(-30);
    lineChart($("chart-requests"), [{ data: rt.map((r) => r.count), color: "#4f8cff" }]);
    const lt = m.latency_timeline.slice(-30);
    lineChart($("chart-latency"), [{ data: lt.map((r) => r.avg ?? 0), color: "#7c5cff" }]);
    const dt = m.drift_timeline.slice(-30);
    lineChart($("chart-drift"), [{ data: dt.map((r) => r.score ?? 0), color: "#2fbf71" }], {
      threshold: m.drift.threshold,
    });

    const versions = Object.keys(m.per_version);
    barChart(
      $("chart-ab"),
      versions.length ? versions : ["–"],
      versions.length
        ? [
            { data: versions.map((v) => m.per_version[v].requests), color: "#4f8cff" },
            { data: versions.map((v) => m.per_version[v].accepts), color: "#2fbf71" },
          ]
        : [{ data: [0], color: "#4f8cff" }]
    );

    // loss curves per registered version
    const lossSeries = Object.entries(m.models)
      .map(([name, info], i) => ({
        name,
        color: ["#4f8cff", "#f5a623", "#2fbf71", "#e7523f"][i % 4],
        data: (info.history || []).map((h) => h.val_loss ?? h.train_loss),
      }))
      .filter((s) => s.data.length);
    if (lossSeries.length) {
      const vals = lossSeries.flatMap((s) => s.data);
      lineChart($("chart-loss"), lossSeries, {
        min: Math.min(...vals) - 0.15,
        max: Math.max(...vals) + 0.15,
      });
    } else {
      const { ctx, w, h } = setupCanvas($("chart-loss"));
      ctx.fillStyle = "#93a0b8";
      ctx.fillText("No training history yet.", 10, h / 2);
    }

    // models table
    $("models-table").innerHTML = Object.entries(m.models)
      .map(([name, v]) => {
        const metrics = v.metrics || {};
        return `<tr>
          <td><strong>${name}</strong></td>
          <td><span class="pill ${v.role}">${v.role}</span></td>
          <td>${new Date(v.created_at).toLocaleString()}</td>
          <td>${metrics.val_loss ?? "–"}</td>
          <td>${metrics.top3_accuracy != null ? (metrics.top3_accuracy * 100).toFixed(1) + "%" : "–"}</td>
          <td class="mono">${v.parameters ? v.parameters.toLocaleString() : "–"}</td>
          <td>
            ${v.role !== "active" ? `<button class="btn secondary" data-activate="${name}">Activate</button>` : ""}
            ${v.role !== "candidate" ? `<button class="btn secondary" data-candidate="${name}">Make candidate</button>` : ""}
          </td>
        </tr>`;
      })
      .join("");

    // suggestions table
    $("suggestions-table").innerHTML = m.recent_suggestions
      .slice(0, 12)
      .map(
        (s) => `<tr>
          <td>${fmtTime(s.t)}</td>
          <td class="mono">${escapeHtml(s.context)}</td>
          <td><strong>${s.top3.map(escapeHtml).join(" · ")}</strong></td>
          <td>${s.version}</td>
          <td>${s.arm}</td>
          <td>${s.latency_ms} ms</td>
          <td>${s.cached ? "hit" : "miss"}</td>
        </tr>`
      )
      .join("");

    // events
    $("events-table").innerHTML = m.events
      .slice(0, 10)
      .map(
        (e) => `<tr>
          <td>${fmtTime(e.t)}</td>
          <td><span class="pill">${e.kind}</span></td>
          <td>${escapeHtml(e.message)}</td>
        </tr>`
      )
      .join("");

    // retrain status
    const rs = m.retrain;
    $("retrain-status").textContent = rs.running
      ? "Retraining in progress…"
      : rs.last_result
        ? `Last run: ${rs.last_result.ok ? "ok → " + rs.last_result.version : "failed"} (${rs.last_result.seconds} s)`
        : "Idle";

    // experiment controls reflect server state
    $("exp-mode").value = m.experiment.mode;
    $("exp-traffic").value = Math.round(m.experiment.candidate_traffic * 100);
    $("exp-traffic-val").textContent = `${Math.round(m.experiment.candidate_traffic * 100)}%`;
  }

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  /* ------------------------------------------------------------ interactions */
  document.addEventListener("click", async (e) => {
    const t = e.target;
    if (t.dataset.activate) {
      await fetch(`/api/models/${t.dataset.activate}/activate`, { method: "POST" });
      refresh();
    } else if (t.dataset.candidate) {
      await fetch(`/api/models/${t.dataset.candidate}/candidate`, { method: "POST" });
      refresh();
    }
  });

  $("exp-traffic").addEventListener("input", (e) => {
    $("exp-traffic-val").textContent = `${e.target.value}%`;
  });

  $("exp-apply").addEventListener("click", async () => {
    await fetch("/api/experiment", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        mode: $("exp-mode").value,
        candidate_traffic: Number($("exp-traffic").value) / 100,
      }),
    });
    refresh();
  });

  $("btn-retrain").addEventListener("click", async () => {
    $("retrain-status").textContent = "triggering...";
    await fetch("/api/retrain", { method: "POST" });
    refresh();
  });

  async function refresh() {
    try {
      const res = await fetch("/api/metrics");
      render(await res.json());
    } catch (e) {
      /* server briefly unavailable */
    }
  }

  refresh();
  setInterval(refresh, 2000);
})();
