(() => {
  const DATA = window.NYX_COMPARISON || {};
  const SYSTEMS = DATA.systems || [];
  const ARGMAX = DATA.argmax_systems || [];
  const STAGES = DATA.optimization_stages || [];
  const PREFILL = DATA.prefill_breakdown || [];
  const SECURITY = DATA.security_params || [];
  const PORTABILITY = DATA.model_portability || [];

  /* ------------------------------------------------------------------
     1. Theme toggle (defaults to crisp light editorial monograph)
     ------------------------------------------------------------------ */
  const root = document.documentElement;
  const themeBtn = document.getElementById("theme-toggle");
  const saved = localStorage.getItem("nyx-theme");
  if (saved === "light" || saved === "dark") {
    root.setAttribute("data-theme", saved);
  }
  const syncThemeLabel = () => {
    if (!themeBtn) return;
    themeBtn.textContent = root.getAttribute("data-theme") === "dark" ? "LIGHT" : "DARK";
  };
  syncThemeLabel();
  if (themeBtn) {
    themeBtn.addEventListener("click", () => {
      const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
      root.setAttribute("data-theme", next);
      localStorage.setItem("nyx-theme", next);
      syncThemeLabel();
      renderChebyshev(Number(document.getElementById("cheb-slider")?.value ?? -18.13));
    });
  }

  /* ------------------------------------------------------------------
     2. Sticky TOC Active Section Spy
     ------------------------------------------------------------------ */
  const tocLinks = Array.from(document.querySelectorAll(".toc-link"));
  const sections = tocLinks
    .map(a => document.querySelector(a.getAttribute("href")))
    .filter(Boolean);

  if ("IntersectionObserver" in window && sections.length) {
    const io = new IntersectionObserver(entries => {
      entries.forEach(entry => {
        if (entry.isIntersecting) {
          const id = "#" + entry.target.id;
          tocLinks.forEach(l => l.classList.toggle("active", l.getAttribute("href") === id));
        }
      });
    }, { rootMargin: "-18% 0px -70% 0px" });
    sections.forEach(s => io.observe(s));
  }

  /* ------------------------------------------------------------------
     3. Figure 1: Architecture / Live 1.057 tok/s Pace Switcher
     ------------------------------------------------------------------ */
  const DEMOS = {
    haiku: [
      "Frozen", " waves", " below", ",\n",
      "Silent", " beam", " cuts", " through", " the", " snow", ",\n",
      "Guiding", " ships", " back", " home", "."
    ],
    code: [
      "def", " is_prime", "(n", "):\n",
      "    if", " n", " <", " 2", ":\n",
      "        return", " False\n",
      "    for", " d", " in", " range", "(2", ",", " int", "(n", "**", "0.5", ")", " +", " 1", "):\n",
      "        if", " n", " %", " d", " ==", " 0", ":\n",
      "            return", " False\n",
      "    return", " True"
    ],
    turing: [
      " the", " development", " of", " theoretical", " computer", " science", ",",
      " providing", " a", " formalisation", " of", " the", " concepts", " of",
      " algorithm", " and", " computation", " with", " the", " Turing", " machine", "."
    ]
  };

  let demoKey = "haiku";
  let demoIdx = 6;
  let demoPlaying = false;
  let demoSpeed = 1;
  let demoTimer = null;
  let phaseTimer = null;

  const outEl = document.getElementById("demo-output");
  const tokCountEl = document.getElementById("demo-tok-count");
  const elapsedEl = document.getElementById("demo-elapsed");
  const wireEl = document.getElementById("demo-wire");
  const cipherEl = document.getElementById("demo-cipher-hex");
  const phaseEls = Array.from(document.querySelectorAll("#pipeline-steps .phase-pill"));

  function pseudoHex(seed) {
    let h = (seed * 2654435761) >>> 0;
    const parts = [];
    for (let i = 0; i < 3; i++) {
      h = ((h ^ (h >>> 13)) * 1274126177) >>> 0;
      parts.push("0x" + (h & 0xffff).toString(16).padStart(4, "0"));
    }
    return `lwe17[${parts.join(" ")} …]`;
  }

  function highlightPhase(name) {
    phaseEls.forEach(el => el.classList.toggle("active", el.dataset.step === name));
  }

  function paintDemo() {
    const toks = DEMOS[demoKey] || [];
    if (!outEl) return;
    outEl.innerHTML = escapeHtml(toks.slice(0, demoIdx).join("")) + '<span class="demo-cursor" aria-hidden="true"></span>';
    if (tokCountEl) tokCountEl.textContent = `${demoIdx} / ${toks.length}`;
    if (elapsedEl) elapsedEl.textContent = `${(demoIdx * 0.94565).toFixed(2)} s`;
    if (wireEl) wireEl.textContent = `${(demoIdx * 57.2).toFixed(1)} kB`;
    if (cipherEl) cipherEl.textContent = pseudoHex(demoIdx + demoKey.length * 17);
  }

  function scheduleNextToken() {
    clearTimeout(demoTimer);
    clearTimeout(phaseTimer);
    if (!demoPlaying) return;
    const stepMs = 945.65 / demoSpeed;
    highlightPhase("decode");
    phaseTimer = setTimeout(() => {
      if (!demoPlaying) return;
      highlightPhase("argmax");
      phaseTimer = setTimeout(() => {
        if (!demoPlaying) return;
        highlightPhase("embed");
      }, stepMs * 0.24);
    }, stepMs * 0.68);

    demoTimer = setTimeout(() => {
      const toks = DEMOS[demoKey] || [];
      demoIdx = demoIdx >= toks.length ? 1 : demoIdx + 1;
      paintDemo();
      scheduleNextToken();
    }, stepMs);
  }

  document.querySelectorAll("[data-fig1]").forEach(btn => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.fig1;
      document.querySelectorAll("[data-fig1]").forEach(b => {
        b.classList.toggle("active", b === btn);
        b.setAttribute("aria-selected", String(b === btn));
      });
      document.querySelectorAll("[data-fig1-pane]").forEach(p => {
        p.classList.toggle("active", p.dataset.fig1Pane === target);
      });
      if (target === "pace") {
        demoPlaying = true;
        const playBtn = document.getElementById("demo-play-btn");
        if (playBtn) playBtn.textContent = "Pause";
        paintDemo();
        scheduleNextToken();
      } else {
        demoPlaying = false;
        clearTimeout(demoTimer);
        clearTimeout(phaseTimer);
      }
    });
  });

  const promptSel = document.getElementById("demo-prompt-select");
  if (promptSel) {
    promptSel.addEventListener("change", () => {
      demoKey = promptSel.value;
      demoIdx = 1;
      paintDemo();
      if (demoPlaying) scheduleNextToken();
    });
  }

  const playBtn = document.getElementById("demo-play-btn");
  if (playBtn) {
    playBtn.addEventListener("click", () => {
      demoPlaying = !demoPlaying;
      playBtn.textContent = demoPlaying ? "Pause" : "Play";
      if (demoPlaying) scheduleNextToken();
      else {
        clearTimeout(demoTimer);
        clearTimeout(phaseTimer);
      }
    });
  }

  const speedBtn = document.getElementById("demo-speed-btn");
  if (speedBtn) {
    speedBtn.addEventListener("click", () => {
      demoSpeed = demoSpeed === 1 ? 3 : 1;
      speedBtn.textContent = demoSpeed === 1 ? "1× real pace (946 ms/tok)" : "3× preview";
      if (demoPlaying) scheduleNextToken();
    });
  }

  paintDemo();

  /* ------------------------------------------------------------------
     4. Figure 2: Nyx vs Bel-0 Dual Charts (GPU count on every bar)
     ------------------------------------------------------------------ */
  function renderBars(targetId, rows, maxVal) {
    const el = document.getElementById(targetId);
    if (!el) return;
    el.innerHTML = rows.map(r => {
      const pct = Math.max(4, Math.min(100, (r.value / maxVal) * 100));
      return `
        <div class="bar-item ${r.isNyx ? "is-nyx" : ""}">
          <div class="bar-top">
            <span class="bar-id">
              <span class="bar-name">${escapeHtml(r.name)}</span>
              <span class="gpu-tag">${escapeHtml(r.gpu)}</span>
            </span>
            <span class="bar-val">${escapeHtml(r.valText)}${r.note ? `<small>${escapeHtml(r.note)}</small>` : ""}</span>
          </div>
          <div class="bar-track">
            <div class="bar-fill" style="width:${pct.toFixed(1)}%"></div>
          </div>
        </div>
      `;
    }).join("");
  }

  const nyxSys = SYSTEMS.find(s => s.id === "nyx");
  const bel0Sys = SYSTEMS.find(s => s.id === "bel0");
  const persSys = SYSTEMS.find(s => s.id === "perseus");

  renderBars("decode-chart", [
    { name: "Bel-0", gpu: bel0Sys?.gpu_badge || "8× B200", value: bel0Sys?.decode_tok_s || 1.7, valText: "1.700 tok/s", isNyx: false },
    { name: "Nyx", gpu: nyxSys?.gpu_badge || "1× B200", value: nyxSys?.decode_tok_s || 1.057, valText: "1.057 tok/s", isNyx: true },
    { name: "Perseus (B200 port)", gpu: "1× B200", value: 0.203, valText: "0.203 tok/s", isNyx: false },
    { name: "Perseus", gpu: persSys?.gpu_badge || "1× RTX PRO 6000", value: persSys?.decode_tok_s || 0.164, valText: "0.164 tok/s", isNyx: false }
  ], 1.75);

  renderBars("prefill-chart", [
    { name: "Bel-0", gpu: bel0Sys?.gpu_badge || "8× B200", value: bel0Sys?.first_token_s || 4.8, valText: "4.8 s", note: "TTFT", isNyx: false },
    { name: "Nyx (batched)", gpu: nyxSys?.gpu_badge || "1× B200", value: nyxSys?.first_token_s || 46.86, valText: "46.9 s", note: "128t", isNyx: true },
    { name: "Perseus", gpu: persSys?.gpu_badge || "1× RTX PRO 6000", value: persSys?.first_token_s || 54.8, valText: "54.8 s", note: "128t", isNyx: false },
    { name: "Nyx (sequential)", gpu: "1× B200", value: 86.7, valText: "86.7 s", note: "seq.", isNyx: false }
  ], 90);

  /* ------------------------------------------------------------------
     5. Table 1: Synchronized Comparison Table
     ------------------------------------------------------------------ */
  const compBody = document.querySelector("#comparison-table tbody");
  function renderComparisonTable(view) {
    if (!compBody) return;
    if (view === "argmax") {
      compBody.innerHTML = ARGMAX.map(a => `
        <tr class="${a.id === "nyx_argmax" ? "row-highlight" : ""}">
          <td>${escapeHtml(a.name)}<span class="sys-model">${escapeHtml(a.model)}</span></td>
          <td><span class="gpu-tag">${escapeHtml(a.gpu_badge)}</span></td>
          <td class="num">—</td>
          <td class="num">${escapeHtml(a.display)}</td>
          <td class="num">${escapeHtml(a.rounds_display)}</td>
          <td>${escapeHtml(a.key_display)}</td>
          <td>${escapeHtml(a.availability)}</td>
        </tr>
      `).join("");
      return;
    }

    compBody.innerHTML = SYSTEMS.map(s => {
      const shortDecode = s.id === "nyx" ? "1.057 tok/s" : s.id === "bel0" ? "1.7 tok/s" : (s.decode_display || "—");
      const shortPrefill = s.first_token_s ? `${s.first_token_s.toFixed(s.first_token_s >= 10 ? 1 : 1)} s` : "—";
      const shortKeys = s.id === "nyx" ? "7.7 GB / client" : s.id === "bel0" ? "≈45 GB shared" : (s.key_display || s.key_model);
      const shortAvail = s.availability === "source available" ? "source avail." : s.availability === "closed preview" ? "closed" : s.availability;
      return `
        <tr class="${s.id === "nyx" ? "row-highlight" : ""}">
          <td>${escapeHtml(s.name)}<span class="sys-model">${escapeHtml(s.model)}</span></td>
          <td><span class="gpu-tag">${escapeHtml(s.gpu_badge || s.hardware)}</span></td>
          <td class="num">${escapeHtml(shortPrefill)}</td>
          <td class="num">${escapeHtml(shortDecode)}</td>
          <td class="num">${escapeHtml(s.rounds_display ?? String(s.client_rounds))}</td>
          <td>${escapeHtml(shortKeys)}</td>
          <td>${escapeHtml(shortAvail)}</td>
        </tr>
      `;
    }).join("");
  }

  renderComparisonTable("llm");
  document.querySelectorAll("[data-table-view]").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-table-view]").forEach(b => {
        b.classList.toggle("active", b === btn);
        b.setAttribute("aria-selected", String(b === btn));
      });
      renderComparisonTable(btn.dataset.tableView);
    });
  });

  /* ------------------------------------------------------------------
     6. Figure 3: Optimization Waterfall
     ------------------------------------------------------------------ */
  const wfEl = document.getElementById("waterfall-chart");
  const roBadge = document.getElementById("stage-readout-badge");
  const roTitle = document.getElementById("stage-readout-title");
  const roDetail = document.getElementById("stage-readout-detail");

  if (wfEl && STAGES.length) {
    const maxMs = 5000;
    const threshPct = (1000 / maxMs) * 100;
    let html = `<div class="wf-axis-note"><span></span><div class="wf-axis-track"><span class="wf-axis-label" style="left:${threshPct}%">1.0 s (1 tok/s)</span></div><span></span></div>`;
    let separated = false;

    STAGES.forEach((st, idx) => {
      const isNi = st.mode === "non_interactive";
      if (isNi && !separated) {
        separated = true;
        html += `<div class="wf-sep">Closed-loop non-interactive · 0 client rounds (128K argmax on GPU)</div>`;
      }
      const isFinal = idx === STAGES.length - 1;
      const pct = Math.max(2, (st.ms / maxMs) * 100);
      const secText = st.ms >= 1000 ? `${(st.ms / 1000).toFixed(2)} s` : `${st.ms.toFixed(1)} ms`;
      html += `
        <div class="wf-row ${isNi ? "is-ni" : ""} ${isFinal ? "is-final active" : ""}" data-stage-idx="${idx}" tabindex="0">
          <span class="wf-label">${escapeHtml(st.label)}</span>
          <div class="wf-track">
            <div class="wf-thresh" style="left:${threshPct}%" title="1.0 s (1 tok/s)"></div>
            <div class="wf-fill" style="width:${pct.toFixed(1)}%"></div>
          </div>
          <span class="wf-ms">${secText}</span>
        </div>
      `;
    });

    wfEl.innerHTML = html;

    const selectStage = idx => {
      const st = STAGES[idx];
      if (!st) return;
      wfEl.querySelectorAll(".wf-row").forEach(r => r.classList.toggle("active", Number(r.dataset.stageIdx) === idx));
      const toks = (1000 / st.ms).toFixed(3);
      if (roBadge) roBadge.textContent = st.mode === "non_interactive" ? "NON-INTERACTIVE · 0 ROUNDS" : "INTERACTIVE · 1 ROUND/TOK";
      if (roTitle) roTitle.textContent = `${st.label} — ${st.ms.toFixed(st.ms < 1000 ? 2 : 1)} ms/tok (${toks} tok/s)`;
      if (roDetail) roDetail.textContent = st.detail;
    };

    wfEl.querySelectorAll(".wf-row").forEach(row => {
      const idx = Number(row.dataset.stageIdx);
      row.addEventListener("mouseenter", () => selectStage(idx));
      row.addEventListener("click", () => selectStage(idx));
      row.addEventListener("focus", () => selectStage(idx));
    });
  }

  /* ------------------------------------------------------------------
     7. Figure 4: 32L Prefill Stacked Breakdown
     ------------------------------------------------------------------ */
  const pfStack = document.getElementById("prefill-stack");
  if (pfStack && PREFILL.length) {
    const palette = {
      cyan: "#0f4c81",
      blue: "#2563eb",
      indigo: "#4f46e5",
      teal: "#0d9488",
      emerald: "#059669",
      slate: "#64748b"
    };
    const total = PREFILL.reduce((acc, p) => acc + p.s, 0);
    const barSegs = PREFILL.map(p =>
      `<div class="pf-seg" style="width:${(p.s / total * 100).toFixed(2)}%;background:${palette[p.color] || "#64748b"}" title="${escapeHtml(p.stage)}: ${p.s.toFixed(2)} s"></div>`
    ).join("");
    const legend = PREFILL.map(p => `
      <div class="pf-row">
        <span class="pf-left"><i class="pf-dot" style="background:${palette[p.color] || "#64748b"}"></i>${escapeHtml(p.stage)}</span>
        <strong>${p.s.toFixed(2)} s</strong>
      </div>
    `).join("");
    pfStack.innerHTML = `<div class="pf-bar">${barSegs}</div><div class="pf-legend">${legend}</div>`;
  }

  /* ------------------------------------------------------------------
     8. Figure 5: Exact Degree-19 Chebyshev Tail Explorer
     ------------------------------------------------------------------ */
  const DEF_A = -0.85, DEF_B = 1.05;
  const DEF_C = [
    0.3554616109764212, 0.5382495128066159, 0.19557273727393218,
    -0.02002114413883282, -0.03461045671936859, 0.01084980082512614,
    0.012042031147345292, -0.006674901202442936, -0.004928379551027801,
    0.004276864852833494, 0.0020391240006634916, -0.002764777684745416,
    -0.0007485967937273814, 0.0017762161226884737, 0.00016526103441329675,
    -0.0011239471578627443, 8.235712816752555e-05, 0.0006956177551375557,
    -0.00016812803546591062, -0.0004179699660566351
  ];
  const WIDE_A = -1.50, WIDE_B = 1.30;

  function fitChebSoftplus(a, b, scale = 0.80, beta = 14.0, deg = 19, M = 1000) {
    const coeffs = [];
    for (let j = 0; j <= deg; j++) {
      let sum = 0;
      for (let k = 0; k < M; k++) {
        const theta = Math.PI * (k + 0.5) / M;
        const u = Math.cos(theta);
        const t = 0.5 * (a + b) + 0.5 * (b - a) * u;
        const bt = beta * t;
        const ft = scale * (bt > 50 ? bt : Math.log1p(Math.exp(Math.min(bt, 50)))) / beta;
        sum += ft * Math.cos(j * theta);
      }
      coeffs.push((j > 0 ? 2.0 / M : 1.0 / M) * sum);
    }
    return coeffs;
  }

  const WIDE_C = fitChebSoftplus(WIDE_A, WIDE_B);

  function chebEval(coeffs, x) {
    let t0 = 1.0, t1 = x;
    let res = coeffs[0] + coeffs[1] * x;
    for (let i = 2; i < coeffs.length; i++) {
      const t2 = 2.0 * x * t1 - t0;
      res += coeffs[i] * t2;
      t0 = t1;
      t1 = t2;
    }
    return res;
  }

  function evalP2(a, b, coeffs, z) {
    const hw = (b - a) / 2.0 * 22.0;
    const ct = (2.0 * 3.0 / 22.0 + (a + b)) / (b - a);
    const tau = z / hw - ct;
    const v = chebEval(coeffs, tau);
    return v * v;
  }

  function fmtSci(val) {
    if (val >= 100) return val.toExponential(2);
    if (val >= 0.01) return val.toFixed(3);
    return val.toExponential(2);
  }

  const chebWrap = document.getElementById("cheb-svg-wrap");
  const chebSlider = document.getElementById("cheb-slider");
  const chebZVal = document.getElementById("cheb-z-val");
  const chebDefVal = document.getElementById("cheb-def-val");
  const chebWideVal = document.getElementById("cheb-wide-val");

  function renderChebyshev(activeZ) {
    if (!chebWrap) return;
    const W = 660, H = 220;
    const padL = 48, padR = 16, padT = 16, padB = 28;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const zMin = -35, zMax = 32;
    const logMin = -8, logMax = 1.6;
    const mapX = z => padL + ((z - zMin) / (zMax - zMin)) * plotW;
    const mapY = v => {
      const lv = Math.max(logMin, Math.min(logMax, Math.log10(Math.max(v, 1e-12))));
      return padT + ((logMax - lv) / (logMax - logMin)) * plotH;
    };

    const isDark = root.getAttribute("data-theme") === "dark";
    const gridCol = isDark ? "rgba(226,232,240,0.09)" : "rgba(17,20,24,0.08)";
    const textCol = isDark ? "#8b9ab0" : "#646e7d";
    const coral = isDark ? "#f87171" : "#b91c1c";
    const emerald = isDark ? "#34d399" : "#047857";
    const accent = isDark ? "#60a5fa" : "#0f4c81";

    const ptsDef = [], ptsWide = [];
    for (let i = 0; i <= 240; i++) {
      const z = zMin + (i / 240) * (zMax - zMin);
      ptsDef.push(`${mapX(z).toFixed(1)},${mapY(evalP2(DEF_A, DEF_B, DEF_C, z)).toFixed(1)}`);
      ptsWide.push(`${mapX(z).toFixed(1)},${mapY(evalP2(WIDE_A, WIDE_B, WIDE_C, z)).toFixed(1)}`);
    }

    const yTicks = [-8, -6, -4, -2, 0];
    const xTicks = [-30, -20, -10, 0, 10, 20, 30];
    const yTop1 = mapY(0.30);
    const xCur = mapX(activeZ);
    const dVal = evalP2(DEF_A, DEF_B, DEF_C, activeZ);
    const wVal = evalP2(WIDE_A, WIDE_B, WIDE_C, activeZ);

    const gridSvg = yTicks.map(e => {
      const y = mapY(Math.pow(10, e)).toFixed(1);
      return `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="${gridCol}" stroke-width="1"/>
              <text x="${padL - 7}" y="${Number(y) + 3}" text-anchor="end" fill="${textCol}" font-size="9.5" font-family="IBM Plex Mono,monospace">1e${e}</text>`;
    }).join("") + xTicks.map(x => {
      const px = mapX(x).toFixed(1);
      return `<line x1="${px}" y1="${padT}" x2="${px}" y2="${H - padB}" stroke="${gridCol}" stroke-width="1"/>
              <text x="${px}" y="${H - 9}" text-anchor="middle" fill="${textCol}" font-size="9.5" font-family="IBM Plex Mono,monospace">${x}</text>`;
    }).join("");

    const xBand1 = mapX(-30).toFixed(1);
    const xBand2 = mapX(-15.7).toFixed(1);

    chebWrap.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Degree-19 Chebyshev softplus squared tail comparison">
        <rect x="${xBand1}" y="${padT}" width="${(Number(xBand2) - Number(xBand1)).toFixed(1)}" height="${plotH}" fill="${emerald}" fill-opacity="0.08"/>
        ${gridSvg}
        <line x1="${padL}" y1="${yTop1.toFixed(1)}" x2="${W - padR}" y2="${yTop1.toFixed(1)}" stroke="${textCol}" stroke-dasharray="3 3" stroke-opacity="0.55"/>
        <text x="${W - padR - 4}" y="${(yTop1 - 4).toFixed(1)}" text-anchor="end" fill="${textCol}" font-size="9" font-family="IBM Plex Mono,monospace">typical top-1 (≈0.30)</text>
        <polyline fill="none" stroke="${coral}" stroke-width="1.8" stroke-dasharray="5 3" points="${ptsDef.join(" ")}"/>
        <polyline fill="none" stroke="${emerald}" stroke-width="2.1" points="${ptsWide.join(" ")}"/>
        <line x1="${xCur.toFixed(1)}" y1="${padT}" x2="${xCur.toFixed(1)}" y2="${H - padB}" stroke="${accent}" stroke-width="1.2" stroke-dasharray="2 2"/>
        <circle cx="${xCur.toFixed(1)}" cy="${mapY(dVal).toFixed(1)}" r="4.2" fill="${coral}"/>
        <circle cx="${xCur.toFixed(1)}" cy="${mapY(wVal).toFixed(1)}" r="4.2" fill="${emerald}"/>
        <text x="${((Number(xBand1) + Number(xBand2)) / 2).toFixed(1)}" y="${mapY(2e-4).toFixed(1)}" text-anchor="middle" fill="${emerald}" font-size="9" font-family="IBM Plex Mono,monospace">safe [-30, -15.7]</text>
      </svg>
    `;

    if (chebZVal) chebZVal.textContent = `${activeZ >= 0 ? "+" : ""}${activeZ.toFixed(2)}σ`;
    if (chebDefVal) chebDefVal.textContent = fmtSci(dVal);
    if (chebWideVal) chebWideVal.textContent = fmtSci(wVal);
  }

  renderChebyshev(-18.13);

  if (chebSlider) {
    chebSlider.addEventListener("input", () => {
      document.querySelectorAll(".preset-btn").forEach(b => b.classList.remove("active"));
      renderChebyshev(Number(chebSlider.value));
    });
  }

  document.querySelectorAll(".preset-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      const z = Number(btn.dataset.z);
      document.querySelectorAll(".preset-btn").forEach(b => b.classList.toggle("active", b === btn));
      if (chebSlider) chebSlider.value = String(z);
      renderChebyshev(z);
    });
  });

  /* ------------------------------------------------------------------
     9. Tables 2 & 3: Security & Model Portability
     ------------------------------------------------------------------ */
  const secBody = document.querySelector("#security-table tbody");
  if (secBody && SECURITY.length) {
    secBody.innerHTML = SECURITY.map(r => `
      <tr class="${r.status === "rejected" ? "row-rejected" : ""}">
        <td>${escapeHtml(r.component)}</td>
        <td class="num">${escapeHtml(r.n)}</td>
        <td class="num">${escapeHtml(r.logQ)}</td>
        <td>${escapeHtml(r.secret)}</td>
        <td class="num">${escapeHtml(r.bdgl16)}</td>
        <td class="num">${escapeHtml(r.matzov)}</td>
        <td><span class="status-tag ${r.status === "pass" ? "status-pass" : "status-rejected"}">${r.status === "pass" ? "PASS" : "REJECTED"}</span></td>
      </tr>
    `).join("");
  }

  const portBody = document.querySelector("#portability-table tbody");
  if (portBody && PORTABILITY.length) {
    portBody.innerHTML = PORTABILITY.map(m => `
      <tr>
        <td><strong>${escapeHtml(m.target)}</strong></td>
        <td><span class="effort-tag effort-${m.level}">${escapeHtml(m.effort)}</span></td>
        <td>${escapeHtml(m.result)}</td>
      </tr>
    `).join("");
  }

  /* ------------------------------------------------------------------
     10. Copy buttons
     ------------------------------------------------------------------ */
  document.querySelectorAll(".copy-btn").forEach(btn => {
    btn.addEventListener("click", async () => {
      const target = document.getElementById(btn.dataset.copyTarget);
      if (!target) return;
      const orig = btn.textContent;
      try {
        await navigator.clipboard.writeText(target.textContent);
        btn.textContent = "Copied";
      } catch {
        btn.textContent = "Select & copy";
      }
      setTimeout(() => { btn.textContent = orig; }, 1600);
    });
  });

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }
})();
