(() => {
  const systems = (window.NYX_COMPARISON && window.NYX_COMPARISON.systems) || [];
  const external = id => id !== 'nyx';
  const label = s => `${s.name} · ${s.gpu_count}× ${s.gpu_model}`;
  const renderBars = (targetId, field, suffix) => {
    const el = document.getElementById(targetId);
    if (!el) return;
    const rows = systems.filter(s => s[field] !== null && s[field] !== undefined);
    const max = Math.max(...rows.map(s => Number(s[field])));
    el.innerHTML = rows.map(s => `<div class="bar-row ${external(s.id) ? 'external' : ''}"><div class="bar-label">${s.name}<small>${s.gpu_count}× ${s.gpu_model}</small></div><div class="bar-track"><div class="bar-fill" style="width:${Math.max(8, Number(s[field]) / max * 100)}%"></div></div><div class="bar-value">${Number(s[field]).toFixed(field === 'decode_tok_s' ? 3 : 1)}${suffix}</div></div>`).join('');
  };
  renderBars('decode-chart', 'decode_tok_s', ' tok/s');
  renderBars('prefill-chart', 'first_token_s', ' s');
  const body = document.querySelector('#comparison-table tbody');
  if (body) body.innerHTML = systems.map(s => `<tr><td><strong>${s.name}</strong></td><td>${s.model}</td><td>${s.hardware}</td><td>${s.decode_tok_s ? `${s.decode_tok_s} tok/s` : 'See source'}</td><td>${s.first_token_s ? `${s.first_token_s} s` : '—'}</td><td>${s.client_rounds}</td><td>${s.eval_key_gb ? `${s.eval_key_gb} GB ${s.key_model.toLowerCase()}` : s.key_model}</td></tr>`).join('');
})();
