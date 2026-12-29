(() => {
  const DATA = window.NYX_COMPARISON || {};
  const SYSTEMS = DATA.systems || [];

  const esc = s => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

  function renderBars(id, rows, max) {
    const el = document.getElementById(id);
    if (!el) return;
    el.innerHTML = rows.map(r => `
      <div class="bar-row ${r.nyx ? "is-nyx" : ""}">
        <div class="bar-top">
          <span class="bar-label">${esc(r.name)} <span class="pill">${esc(r.gpu)}</span></span>
          <span class="bar-val">${esc(r.val)}${r.note ? `<small>${esc(r.note)}</small>` : ""}</span>
        </div>
        <div class="bar-track"><div class="bar-fill" style="width:${Math.max(5, Math.min(100, r.v / max * 100)).toFixed(1)}%"></div></div>
      </div>
    `).join("");
  }

  const nyx = SYSTEMS.find(s => s.id === "nyx");
  const bel0 = SYSTEMS.find(s => s.id === "bel0");
  const perseus = SYSTEMS.find(s => s.id === "perseus");

  renderBars("decode-chart", [
    { name: "Bel-0", gpu: bel0?.gpu_badge || "8× B200", v: bel0?.decode_tok_s || 1.7, val: "1.700 tok/s", nyx: false },
    { name: "Nyx", gpu: nyx?.gpu_badge || "1× B200", v: nyx?.decode_tok_s || 1.057, val: "1.057 tok/s", nyx: true },
    { name: "Perseus (port)", gpu: "1× B200", v: 0.203, val: "0.203 tok/s", nyx: false },
    { name: "Perseus", gpu: perseus?.gpu_badge || "1× RTX PRO 6000", v: perseus?.decode_tok_s || 0.164, val: "0.164 tok/s", nyx: false }
  ], 1.75);

  renderBars("prefill-chart", [
    { name: "Bel-0", gpu: bel0?.gpu_badge || "8× B200", v: bel0?.first_token_s || 4.8, val: "4.8 s", note: "TTFT", nyx: false },
    { name: "Nyx (batched)", gpu: nyx?.gpu_badge || "1× B200", v: nyx?.first_token_s || 46.86, val: "46.9 s", note: "128t", nyx: true },
    { name: "Perseus", gpu: perseus?.gpu_badge || "1× RTX PRO 6000", v: perseus?.first_token_s || 54.8, val: "54.8 s", note: "128t", nyx: false }
  ], 60);

  const tbody = document.querySelector("#comparison-table tbody");
  if (tbody && SYSTEMS.length) {
    tbody.innerHTML = SYSTEMS.map(s => {
      const decode = s.id === "nyx" ? "1.057 tok/s" : s.id === "bel0" ? "1.7 tok/s" : (s.decode_display || "—");
      const prefill = s.first_token_s ? `${s.first_token_s.toFixed(1)} s` : "—";
      const keys = s.id === "nyx" ? "7.70 GB / client" : s.id === "bel0" ? "≈45 GB shared" : (s.key_display || s.key_model);
      const src = s.availability === "source available" ? "source avail." : s.availability === "closed preview" ? "closed" : s.availability;
      return `
        <tr class="${s.id === "nyx" ? "is-nyx" : ""}">
          <td>${esc(s.name)}<span class="sub-model">${esc(s.model)}</span></td>
          <td><span class="pill ${s.id === "nyx" ? "pill-nyx" : ""}">${esc(s.gpu_badge || s.hardware)}</span></td>
          <td class="num">${esc(prefill)}</td>
          <td class="num">${esc(decode)}</td>
          <td class="num">${esc(s.rounds_display ?? String(s.client_rounds))}</td>
          <td>${esc(keys)}</td>
          <td>${esc(src)}</td>
        </tr>
      `;
    }).join("");
  }

  document.querySelectorAll(".copy-btn").forEach(btn => {
    btn.addEventListener("click", async () => {
      const el = document.getElementById(btn.dataset.copy);
      if (!el) return;
      const prev = btn.textContent;
      try {
        await navigator.clipboard.writeText(el.textContent);
        btn.textContent = "Copied";
      } catch {
        btn.textContent = "Select";
      }
      setTimeout(() => { btn.textContent = prev; }, 1400);
    });
  });
})();
