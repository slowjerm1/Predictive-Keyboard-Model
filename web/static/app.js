/* Predictive keyboard front-end: debounced suggestions + click-to-insert feedback. */
(function () {
  const ta = document.getElementById("context");
  const bar = document.getElementById("suggest-bar");
  const chips = Array.from(bar.querySelectorAll(".chip"));
  const badges = {
    model: document.getElementById("model-badge"),
    arm: document.getElementById("arm-badge"),
    latency: document.getElementById("latency-badge"),
    cache: document.getElementById("cache-badge"),
    drift: document.getElementById("drift-badge"),
  };

  let timer = null;
  let inflight = 0;
  let currentVersion = "—";

  function setChips(suggestions) {
    chips.forEach((chip, i) => {
      const s = suggestions[i];
      if (s) {
        chip.dataset.word = s.word;
        chip.innerHTML = `<span class="w">${escapeHtml(s.word)}</span><span class="p">${(s.prob * 100).toFixed(1)}%</span>`;
        chip.classList.remove("loading");
      } else {
        chip.dataset.word = "";
        chip.innerHTML = `<span class="w">–</span>`;
      }
    });
  }

  function escapeHtml(s) {
    return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  async function fetchSuggestions() {
    const context = ta.value.trim();
    if (!context) {
      setChips([]);
      return;
    }
    inflight++;
    chips.forEach((c) => c.classList.add("loading"));
    try {
      const res = await fetch(`/api/suggest?context=${encodeURIComponent(context)}&top_k=3`);
      if (!res.ok) throw new Error("suggest failed");
      const data = await res.json();
      setChips(data.suggestions);
      currentVersion = data.version;
      badges.model.textContent = `Model: ${data.version}`;
      badges.arm.textContent =
        `Arm: ${data.arm}` +
        (data.shadow
          ? ` · Shadow (${data.shadow.version}): ${data.shadow.top3.map((s) => s.word).join(", ")}`
          : "");
      badges.latency.textContent = `Latency: ${data.latency_ms.toFixed(1)} ms`;
      badges.cache.textContent = `Cache: ${data.cached ? "hit" : "miss"}`;
      badges.cache.className = "badge " + (data.cached ? "ok" : "");
    } catch (err) {
      badges.model.textContent = "Model: error";
    } finally {
      inflight--;
    }
  }

  async function refreshDrift() {
    try {
      const res = await fetch("/api/drift");
      const d = await res.json();
      badges.drift.textContent = `Drift (JS): ${d.score.toFixed(3)} · ${d.drifted ? "DRIFTED" : "OK"}`;
      badges.drift.className = "badge drift " + (d.drifted ? "bad" : "ok");
    } catch (e) { /* ignore */ }
  }

  ta.addEventListener("input", () => {
    clearTimeout(timer);
    timer = setTimeout(fetchSuggestions, 250);
  });

  chips.forEach((chip) => {
    chip.addEventListener("click", async () => {
      const word = chip.dataset.word;
      if (!word) return;
      ta.value = ta.value.replace(/\s*$/, "") + " " + word;
      fetch("/api/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ context: ta.value, word, version: currentVersion }),
      }).catch(() => {});
      fetchSuggestions();
      ta.focus();
    });
  });

  fetchSuggestions();
  refreshDrift();
  setInterval(refreshDrift, 5000);
})();
