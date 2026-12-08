/* BIST Quant Terminal v3.5 — Complete All-BIST (649 Instruments) Frontend */

const state = {
  items: [],
  sectors: [],
  counts: null,
  regime: null,
  fullBreadth: null,
  xuUsd: null,
  usdtryRate: 51.04,
  currency: "TRY",
  marketFilter: "ALL",
  signalFilter: "ALL",
  sortCol: "composite_score",
  sortDir: "desc",
  page: 1,
  pageSize: 50,
  activeReport: null,
  activeCandles: [],
  lastEquityCurve: null,
  lastBenchKey: "buy_hold",
  lastMonteCarlo: null,
  portfolio: null,
};

const $ = (id) => document.getElementById(id);

function fmtTry(v) {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return "₺" + Number(v).toLocaleString("tr-TR", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}

function fmtUsd(v) {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return "$" + Number(v).toLocaleString("en-US", { minimumFractionDigits: 3, maximumFractionDigits: 3 });
}

function fmtPx(tryVal, usdVal) {
  return state.currency === "USD" ? fmtUsd(usdVal ?? tryVal / Math.max(state.usdtryRate, 0.1)) : fmtTry(tryVal);
}

function fmtPct(v, digits = 2) {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  const n = Number(v);
  return `${n >= 0 ? "+" : ""}${n.toFixed(digits)}%`;
}

function getCssVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

function showToast(msg) {
  const el = document.createElement("div");
  el.className = "toast";
  el.textContent = msg;
  $("toast-container").appendChild(el);
  setTimeout(() => el.remove(), 3500);
}

async function api(url, opts = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...opts,
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
  return data;
}

function setupRetinaCanvas(canvas, cssHeight) {
  const dpr = Math.max(1, window.devicePixelRatio || 1);
  const cssWidth = canvas.parentElement?.clientWidth || canvas.clientWidth || 760;
  canvas.style.width = `${cssWidth}px`;
  canvas.style.height = `${cssHeight}px`;
  canvas.width = Math.round(cssWidth * dpr);
  canvas.height = Math.round(cssHeight * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, W: cssWidth, H: cssHeight };
}

/* ---------------- NAVIGATION, THEME & CURRENCY ---------------- */
function switchTab(tabName) {
  document.querySelectorAll(".nav-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabName));
  document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tabName}`));
  if (tabName === "heatmap") renderHeatmap();
  if (tabName === "portfolio") loadPortfolio();
  if (tabName === "settings") { loadSettings(); loadBrokers(); }
  if (tabName === "analyzer" && state.activeCandles.length) {
    drawPriceChart(state.activeCandles, state.activeReport);
    drawRsiChart(state.activeCandles);
  }
  if (tabName === "backtest") {
    if (state.lastEquityCurve) drawEquityCurve(state.lastEquityCurve, state.lastBenchKey);
    if (state.lastMonteCarlo) drawMonteCarloChart(state.lastMonteCarlo);
  }
}

document.querySelectorAll(".nav-btn").forEach((btn) => btn.addEventListener("click", () => switchTab(btn.dataset.tab)));

$("theme-toggle").addEventListener("click", () => {
  const root = document.documentElement;
  const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
  root.setAttribute("data-theme", next);
  $("theme-toggle").textContent = next === "dark" ? "Açık Mod" : "Koyu Mod";
  if (state.activeCandles.length) {
    drawPriceChart(state.activeCandles, state.activeReport);
    drawRsiChart(state.activeCandles);
  }
  if (state.lastEquityCurve) drawEquityCurve(state.lastEquityCurve, state.lastBenchKey);
  if (state.lastMonteCarlo) drawMonteCarloChart(state.lastMonteCarlo);
});

document.querySelectorAll("[data-ccy]").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.currency = btn.dataset.ccy;
    document.querySelectorAll("[data-ccy]").forEach((x) => x.classList.toggle("active", x.dataset.ccy === state.currency));
    $("th-price").textContent = `Fiyat (${state.currency === "USD" ? "$" : "₺"})`;
    renderScreenerTable();
  });
});

$("global-jump").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && e.target.value.trim()) {
    openAnalyzer(e.target.value.trim().toUpperCase());
    e.target.value = "";
  }
});

/* ---------------- TELEMETRY & SCREENER (ALL 649 BIST) ---------------- */
function renderTelemetry(data) {
  const regime = data.regime;
  const fb = data.full_breadth;
  const xuUsd = data.xu100_usd;
  const c = data.counts || {};
  state.regime = regime;
  state.fullBreadth = fb;
  state.xuUsd = xuUsd;
  state.usdtryRate = data.usdtry_rate || 51.04;

  if (regime) {
    const badge = $("regime-badge");
    badge.textContent = regime.label_tr;
    badge.className = `regime-tag ${regime.state}`;
    $("regime-price").textContent = Number(regime.xu100_close).toLocaleString("tr-TR", { minimumFractionDigits: 2 });
    const chgEl = $("regime-chg");
    chgEl.textContent = fmtPct(regime.xu100_change_pct);
    chgEl.className = `mono ${regime.xu100_change_pct >= 0 ? "pos" : "neg"}`;
    $("regime-summary").textContent = regime.summary_tr;
    $("regime-mult").textContent = `Çarpan ${regime.risk_multiplier}x · AL ≥ ${regime.min_buy_score}`;
  }
  if (xuUsd) {
    $("regime-usd").textContent = `· $${Number(xuUsd.price_usd).toFixed(1)}`;
  }
  $("tele-usdtry").textContent = `USD/TRY ₺${Number(state.usdtryRate).toFixed(2)}`;
  $("tele-asof").textContent = `Veri: ${data.as_of || "Canlı"} · Kaynak: ${data.source || "BIST"}`;

  if (fb) {
    const tot = Math.max(1, fb.total);
    const upW = (fb.advancing / tot) * 100;
    const flW = (fb.unchanged / tot) * 100;
    const dnW = Math.max(0, 100 - upW - flW);
    $("full-breadth-bar").innerHTML = `<div class="bb-up" style="width:${upW}%"></div><div class="bb-flat" style="width:${flW}%"></div><div class="bb-down" style="width:${dnW}%"></div>`;
    $("breadth-rsi").textContent = `Ort. RSI ${fb.avg_rsi}`;
    $("breadth-counts").textContent = `+${fb.advancing} / =${fb.unchanged} / -${fb.declining} · EMA50+: %${fb.pct_above_ema50}`;
    $("tele-turnover").textContent = `Hacim ₺${(fb.total_turnover_try / 1e9).toFixed(1)} Mlr`;
  }

  $("telemetry-signals").innerHTML =
    `<span class="pos">AL ${(c.STRONG_BUY || 0) + (c.BUY || 0)}</span> · ` +
    `<span style="color:var(--primary)">⚡ Tepki ${c.MEAN_REVERSION || 0}</span> · ` +
    `<span class="warn">İzle ${c.HOLD || 0}</span> · ` +
    `<span class="neg">SAT ${(c.SELL || 0) + (c.STRONG_SELL || 0)}</span>`;
  $("telemetry-illusion").textContent = `${c.INFLATION_ILLUSION || 0} hissede TL artı / USD eksi (Enflasyon İllüzyonu)`;

  const byMkt = c.by_submarket || {};
  const byTier = c.by_tier || {};
  $("mkt-cnt-ALL").textContent = data.total_count || state.items.length;
  $("mkt-cnt-BIST30").textContent = byTier.bist30 || 30;
  $("mkt-cnt-BIST100").textContent = byTier.bist100 || 100;
  $("mkt-cnt-STARS").textContent = byMkt.STARS || 0;
  $("mkt-cnt-MAIN").textContent = byMkt.MAIN || 0;
  $("mkt-cnt-SUBMARKET").textContent = byMkt.SUBMARKET || 0;
  $("mkt-cnt-YIP_POIP").textContent = (byMkt.WL || 0) + (byMkt.PMTP || 0);
  $("mkt-cnt-BYF").textContent = byMkt.BYF || 0;

  $("cnt-all").textContent = data.total_count || state.items.length;
  $("cnt-buy").textContent = (c.STRONG_BUY || 0) + (c.BUY || 0);
  $("cnt-mr").textContent = c.MEAN_REVERSION || 0;
  $("cnt-hold").textContent = c.HOLD || 0;
  $("cnt-sell").textContent = (c.SELL || 0) + (c.STRONG_SELL || 0);
}

async function loadAllBistScreener(refresh = false) {
  $("scanner-tbody").innerHTML = `<tr><td colspan="13" class="empty-cell">Tüm 649 Borsa İstanbul enstrümanı canlı taranıyor…</td></tr>`;
  try {
    const equity = Number($("global-equity")?.value) || 250000;
    const risk = Number($("global-risk")?.value) || 1.0;
    const data = await api(`/api/screener/all?equity=${equity}&risk_pct=${risk}&refresh=${refresh}`);
    state.items = data.items || [];
    state.sectors = data.sectors || [];
    state.counts = data.counts || {};
    renderTelemetry(data);

    const secSel = $("scan-sector");
    const prev = secSel.value;
    secSel.innerHTML =
      `<option value="ALL">Tüm Sektörler (${state.items.length})</option>` +
      state.sectors.map((s) => `<option value="${s.sector}">${s.sector} (${s.count})</option>`).join("");
    if (state.sectors.some((s) => s.sector === prev)) secSel.value = prev;

    $("brand-sub").textContent = `${data.total_count} Borsa İstanbul Enstrümanı · TL/USD · ML · Çift Strateji + PPF`;
    $("bist-symbol-list").innerHTML = state.items
      .map((s) => `<option value="${s.symbol}">${s.name} — ${s.submarket_tr} (${s.sector})</option>`)
      .join("");

    state.page = 1;
    renderScreenerTable();
    if ($("tab-heatmap").classList.contains("active")) renderHeatmap();
  } catch (err) {
    $("scanner-tbody").innerHTML = `<tr><td colspan="13" class="empty-cell neg">Tarama hatası: ${err.message}</td></tr>`;
  }
}

function calcDynamicLots(item) {
  const equity = Number($("global-equity")?.value) || 250000;
  const riskPct = Number($("global-risk")?.value) || 1.0;
  const mult = state.regime ? state.regime.risk_multiplier : 1.0;
  const tp = item.trade_plan || {};
  const px = item.price || 1;
  const rps = Math.max(px * 0.015, px - (tp.stop_loss || px * 0.95));
  const riskBudget = equity * (riskPct / 100) * mult;
  return Math.max(0, Math.floor(Math.min(riskBudget / rps, (equity * 0.2) / px)));
}

function getSortValue(item, col) {
  if (col === "mr_score") return item.mean_reversion?.score ?? 0;
  if (col === "stop_loss") return item.trade_plan?.stop_loss ?? 0;
  if (col === "suggested_shares") return calcDynamicLots(item);
  const v = item[col];
  if (v === null || v === undefined) return -999999;
  return v;
}

function getFilteredItems() {
  const q = $("scan-search").value.trim().toLowerCase();
  const sector = $("scan-sector").value;
  return state.items.filter((x) => {
    if (state.marketFilter === "BIST30" && !x.is_bist30) return false;
    if (state.marketFilter === "BIST100" && !x.is_bist100) return false;
    if (state.marketFilter === "YIP_POIP" && !["WL", "PMTP"].includes(x.submarket)) return false;
    if (!["ALL", "BIST30", "BIST100", "YIP_POIP"].includes(state.marketFilter) && x.submarket !== state.marketFilter) return false;

    if (state.signalFilter === "BUY_ALL" && !["BUY", "STRONG_BUY"].includes(x.signal)) return false;
    if (state.signalFilter === "HOLD" && x.signal !== "HOLD") return false;
    if (state.signalFilter === "SELL_ALL" && !["SELL", "STRONG_SELL"].includes(x.signal)) return false;
    if (state.signalFilter === "MR" && !x.mean_reversion?.triggered) return false;
    if (state.signalFilter === "VALUE_MOM" && !(["A", "B"].includes(x.fund_grade) && x.composite_score >= 0)) return false;
    if (state.signalFilter === "SAFE_ONLY" && (x.safety_risk || ["WL", "PMTP"].includes(x.submarket))) return false;

    if (sector !== "ALL" && x.sector !== sector) return false;
    if (q && !x.symbol.toLowerCase().includes(q) && !x.name.toLowerCase().includes(q)) return false;
    return true;
  });
}

function renderScreenerTable() {
  const rows = getFilteredItems();
  const dir = state.sortDir === "asc" ? 1 : -1;
  rows.sort((a, b) => {
    const va = getSortValue(a, state.sortCol);
    const vb = getSortValue(b, state.sortCol);
    if (typeof va === "string" || typeof vb === "string") return String(va).localeCompare(String(vb), "tr") * dir;
    return (va - vb) * dir;
  });

  const total = rows.length;
  const pageSize = Number($("scan-page-size").value) || 50;
  const totalPages = Math.max(1, Math.ceil(total / pageSize));
  state.page = Math.min(state.page, totalPages);
  const startIdx = (state.page - 1) * pageSize;
  const slice = rows.slice(startIdx, startIdx + pageSize);

  $("pag-info").textContent = `${total} sonuçtan ${total ? startIdx + 1 : 0}–${startIdx + slice.length} arası (Katalog: ${state.items.length} BIST)`;
  $("pag-pages").textContent = `Sayfa ${state.page} / ${totalPages}`;
  $("pag-prev").disabled = state.page <= 1;
  $("pag-next").disabled = state.page >= totalPages;

  if (!slice.length) {
    $("scanner-tbody").innerHTML = `<tr><td colspan="13" class="empty-cell">Seçili filtrelere uygun BIST enstrümanı bulunamadı.</td></tr>`;
    return;
  }

  $("scanner-tbody").innerHTML = slice
    .map((r) => {
      const sc = r.composite_score;
      const halfW = Math.min(50, Math.abs(sc) / 2);
      const fillStyle =
        sc >= 0
          ? `left:50%;width:${halfW}%;background:${sc >= 35 ? "var(--buy)" : "var(--primary)"}`
          : `left:${50 - halfW}%;width:${halfW}%;background:${sc <= -30 ? "var(--sell)" : "var(--hold)"}`;

      const tierBadge = r.is_bist30 ? `<span class="tier-tag">B30</span>` : r.is_bist100 ? `<span class="tier-tag">B100</span>` : "";
      const mr = r.mean_reversion || {};
      const mrCell = mr.triggered
        ? `<span class="mr-pill">⚡ ${mr.score}</span>`
        : `<span class="muted">${mr.score ?? 0}</span>`;
      const tp = r.trade_plan || {};
      const lot = calcDynamicLots(r);

      const usd1y = r.perf_1y_usd_pct;
      const usdCell =
        usd1y === null || usd1y === undefined
          ? `<span class="muted">—</span>`
          : `<span class="${usd1y >= 0 ? "pos" : "neg"}">${fmtPct(usd1y, 1)}</span>${
              r.inflation_illusion ? ` <span class="warn" title="TL pozitif ama USD bazında erime">⚠</span>` : ""
            }`;

      const fundLabel = r.pe_ratio ? `${r.pe_ratio.toFixed(1)}x` : "—";
      const safetyHint = r.safety_risk ? ` <span class="neg" title="${r.safety_note_tr}">●</span>` : "";

      return `
        <tr class="clickable-row" onclick="openAnalyzer('${r.symbol}')">
          <td>
            <div class="sym-cell">
              <div class="sym-code-row"><span class="sym-code">${r.symbol}</span>${tierBadge}${safetyHint}</div>
              <span class="sym-meta">${r.name} · ${r.sector}</span>
            </div>
          </td>
          <td><span class="mkt-pill mkt-${r.submarket}">${r.submarket_tr}</span></td>
          <td><span class="signal-pill sig-${r.signal}">${r.signal_tr}</span></td>
          <td class="num">
            <div class="bi-score">
              <span>${sc >= 0 ? "+" : ""}${sc.toFixed(1)}</span>
              <div class="bi-track"><div class="bi-zero"></div><div class="bi-fill" style="${fillStyle}"></div></div>
            </div>
          </td>
          <td class="num">${fmtPx(r.price, r.price_usd)}</td>
          <td class="num ${r.change_pct >= 0 ? "pos" : "neg"}">${fmtPct(r.change_pct)}</td>
          <td class="num ${r.perf_1m_pct >= 0 ? "pos" : "neg"}">${fmtPct(r.perf_1m_pct, 1)}</td>
          <td class="num">${usdCell}</td>
          <td class="num ${r.rsi <= 32 ? "pos" : r.rsi >= 72 ? "warn" : ""}">${r.rsi.toFixed(1)}</td>
          <td class="num">${mrCell}</td>
          <td class="num">${fundLabel} <span class="grade-badge grade-${r.fund_grade}">${r.fund_grade}</span></td>
          <td class="num"><span class="neg">${fmtTry(tp.stop_loss)}</span> / <span class="pos">${fmtTry(tp.take_profit_1)}</span></td>
          <td class="num">${lot.toLocaleString("tr-TR")}</td>
        </tr>
      `;
    })
    .join("");
}

document.querySelectorAll("[data-market]").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("[data-market]").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.marketFilter = btn.dataset.market;
    state.page = 1;
    renderScreenerTable();
  });
});

document.querySelectorAll("[data-signal-filter]").forEach((chip) => {
  chip.addEventListener("click", () => {
    document.querySelectorAll("[data-signal-filter]").forEach((c) => c.classList.remove("active"));
    chip.classList.add("active");
    state.signalFilter = chip.dataset.signalFilter;
    state.page = 1;
    renderScreenerTable();
  });
});

document.querySelectorAll("#scanner-table th.sortable").forEach((th) => {
  th.addEventListener("click", () => {
    const col = th.dataset.sort;
    if (state.sortCol === col) {
      state.sortDir = state.sortDir === "desc" ? "asc" : "desc";
    } else {
      state.sortCol = col;
      state.sortDir = col === "symbol" || col === "submarket" ? "asc" : "desc";
    }
    document.querySelectorAll("#scanner-table th.sortable").forEach((h) => {
      h.classList.remove("sort-active");
      h.textContent = h.textContent.replace(/ [↓↑]$/, "");
    });
    th.classList.add("sort-active");
    th.textContent = `${th.textContent} ${state.sortDir === "desc" ? "↓" : "↑"}`;
    state.page = 1;
    renderScreenerTable();
  });
});

$("scan-sector").addEventListener("change", () => { state.page = 1; renderScreenerTable(); });
$("scan-search").addEventListener("input", () => { state.page = 1; renderScreenerTable(); });
$("scan-page-size").addEventListener("change", () => { state.page = 1; renderScreenerTable(); });
$("pag-prev").addEventListener("click", () => { if (state.page > 1) { state.page--; renderScreenerTable(); } });
$("pag-next").addEventListener("click", () => { state.page++; renderScreenerTable(); });
$("global-equity").addEventListener("change", renderScreenerTable);
$("global-risk").addEventListener("change", renderScreenerTable);
$("btn-run-scan").addEventListener("click", () => loadAllBistScreener(true));
$("btn-sync-universe").addEventListener("click", async () => {
  try {
    const res = await api("/api/universe/sync", { method: "POST" });
    showToast(`BIST kataloğu yenilendi: ${res.total_stocks} enstrüman.`);
    loadAllBistScreener(true);
  } catch (err) {
    showToast(`Katalog yenileme hatası: ${err.message}`);
  }
});

/* ---------------- SECTOR HEATMAP (ALL 649) ---------------- */
function renderHeatmap() {
  const grid = $("sector-heatmap-grid");
  if (!state.sectors.length) {
    grid.innerHTML = `<p class="muted">Sektör verisi yükleniyor…</p>`;
    return;
  }
  grid.innerHTML = state.sectors
    .map((s) => {
      const upPct = Math.round((s.advancing / Math.max(1, s.count)) * 100);
      const chgCls = s.avg_change_pct >= 0 ? "pos" : "neg";
      return `
        <div class="sector-tile" onclick="filterBySector('${s.sector.replace(/'/g, "\\'")}')">
          <div class="sector-top">
            <span class="sector-name">${s.sector}</span>
            <span class="count-badge mono">${s.count} hisse</span>
          </div>
          <div class="sector-chg mono ${chgCls}">${fmtPct(s.avg_change_pct)} <span class="muted" style="font-size:11px;font-weight:500">· Skor ${s.avg_score >= 0 ? "+" : ""}${s.avg_score}</span></div>
          <div class="breadth-bar" style="margin:8px 0 6px"><div class="bb-up" style="width:${upPct}%"></div><div class="bb-down" style="width:${100 - upPct}%"></div></div>
          <div class="tele-sub mono">Yükselen %${upPct} · Tepki ${s.mr_count} · Lider: ${s.top_symbol} (${fmtPct(s.top_change_pct, 1)})</div>
        </div>
      `;
    })
    .join("");
}

window.filterBySector = function (sector) {
  $("scan-sector").value = sector;
  state.page = 1;
  switchTab("screener");
  renderScreenerTable();
};

/* ---------------- ANALYZER ---------------- */
window.openAnalyzer = function (symbol) {
  $("analyze-symbol").value = symbol;
  switchTab("analyzer");
  loadAnalysis(symbol);
};

async function loadAnalysis(symbol) {
  const sym = (symbol || $("analyze-symbol").value || "THYAO").trim().toUpperCase();
  const tf = $("analyze-timeframe").value;
  try {
    const data = await api(`/api/analyze/${sym}?timeframe=${tf}`);
    state.activeReport = data.report;
    state.activeCandles = data.candles || [];
    renderAnalysis(data.report, state.activeCandles);
  } catch (err) {
    showToast(`Analiz hatası (${sym}): ${err.message}`);
  }
}

function renderAnalysis(r, candles) {
  $("an-title").textContent = `${r.symbol} — ${r.name}`;
  const pill = $("an-signal-pill");
  pill.textContent = r.signal_tr;
  pill.className = `signal-pill sig-${r.signal}`;
  $("an-subtitle").textContent = `${r.sector} · ${r.timeframe.toUpperCase()} · ${r.source} · ${r.as_of}`;
  $("an-price").textContent = fmtTry(r.price);
  const chg = $("an-chg");
  chg.textContent = fmtPct(r.change_pct);
  chg.className = `price-chg mono ${r.change_pct >= 0 ? "pos" : "neg"}`;

  $("an-score").textContent = `${r.composite_score >= 0 ? "+" : ""}${r.composite_score.toFixed(1)}`;
  $("an-score").className = `mono score-big ${r.composite_score >= 35 ? "pos" : r.composite_score <= -30 ? "neg" : ""}`;
  $("an-conf").textContent = `%${r.confidence.toFixed(0)}`;

  const pillars = [
    ["Trend (%30)", r.pillars.trend],
    ["Momentum (%25)", r.pillars.momentum],
    ["Hacim (%20)", r.pillars.volume],
    ["Yapı & D/D (%15)", r.pillars.structure],
    ["XU100 RS (%10)", r.pillars.relative_strength],
  ];
  $("pillar-bars").innerHTML = pillars
    .map(([label, val]) => {
      const pct = Math.max(4, Math.min(100, (val + 100) / 2));
      const color = val >= 20 ? "var(--buy)" : val <= -20 ? "var(--sell)" : "var(--hold)";
      return `<div class="pillar-row"><span>${label}</span><div class="pillar-track"><div class="pillar-fill" style="width:${pct}%;background:${color}"></div></div><span class="mono" style="text-align:right">${val >= 0 ? "+" : ""}${val.toFixed(0)}</span></div>`;
    })
    .join("");

  const cloudTxt = r.indicators.ichimoku_cloud_pos === 1 ? "Bulut Üstü (+)" : r.indicators.ichimoku_cloud_pos === -1 ? "Bulut Altı (-)" : "Bulut İçi";
  let extra = `<strong>Ichimoku:</strong> ${cloudTxt}`;
  if (r.mtf_confirmation) extra += ` · <strong>4H Skor:</strong> <span class="mono">${r.mtf_confirmation.score >= 0 ? "+" : ""}${r.mtf_confirmation.score}</span>`;
  $("mtf-box").classList.remove("hidden");
  $("mtf-box").innerHTML = extra;

  const f = r.fundamentals || {}, g = r.safety_guard || {}, usd = r.usd_analysis || {}, ml = r.ml_meta || {}, mr = r.mean_reversion || {}, kap = r.kap_catalysts || {};
  $("fundamental-grid").innerHTML = `
    <div class="kv-item"><span>Temel Not / Skor</span><strong class="mono">${f.grade || "—"} (${f.quality_score ?? "—"}/100)</strong></div>
    <div class="kv-item"><span>F/K · PD/DD</span><strong class="mono">${f.pe_ratio ?? "—"} · ${f.pb_ratio ?? "—"}</strong></div>
    <div class="kv-item"><span>USD Fiyat / 1Y USD</span><strong class="mono">${usd.price_usd ? "$" + usd.price_usd : "—"} · ${usd.change_1y_usd_pct != null ? fmtPct(usd.change_1y_usd_pct, 1) : "—"}</strong></div>
    <div class="kv-item"><span>ML TP1 Olasılığı</span><strong class="mono ${ml.passed_filter ? "pos" : "neg"}">${ml.win_probability_pct != null ? "%" + ml.win_probability_pct : "—"} (AUC ${ml.oos_auc ?? "—"})</strong></div>
    <div class="kv-item"><span>Tepki (Mean-Rev)</span><strong class="mono">${mr.score != null ? mr.score + "/100" : "—"} (${mr.triggered ? "TEPKİ AL" : "Yok"})</strong></div>
    <div class="kv-item"><span>KAP / VBTS</span><strong class="mono ${g.vbts_risk || kap.has_vbts_news ? "neg" : "pos"}">${kap.label_tr || (g.vbts_risk ? "VBTS RİSK" : "TEMİZ")}</strong></div>
  `;

  const tp = r.trade_plan, sr = r.support_resistance;
  $("trade-plan-grid").innerHTML = `
    <div class="kv-item"><span>Giriş Fiyatı</span><strong class="mono">${fmtTry(tp.entry_price)}</strong></div>
    <div class="kv-item"><span>Stop-Loss (-%${tp.stop_distance_pct})</span><strong class="mono neg">${fmtTry(tp.stop_loss)}</strong></div>
    <div class="kv-item"><span>Hedef 1 (2R · +%${tp.tp1_gain_pct})</span><strong class="mono pos">${fmtTry(tp.take_profit_1)}</strong></div>
    <div class="kv-item"><span>Hedef 2 (3.5R · +%${tp.tp2_gain_pct})</span><strong class="mono pos">${fmtTry(tp.take_profit_2)}</strong></div>
    <div class="kv-item"><span>Önerilen Lot</span><strong class="mono">${tp.suggested_shares.toLocaleString("tr-TR")} adet</strong></div>
    <div class="kv-item"><span>Destek / Direnç</span><strong class="mono">${sr.nearest_support || "—"} / ${sr.nearest_resistance || "—"}</strong></div>
  `;
  $("trade-plan-note").textContent = tp.sizing_note_tr;

  $("reasons-list").innerHTML = (r.reasons.length ? r.reasons : ["Belirgin yükseliş tetikleyicisi oluşmadı."]).map((x) => `<li>${x}</li>`).join("");
  $("warnings-list").innerHTML = r.warnings.map((x) => `<li>${x}</li>`).join("");
  const headlines = kap.headlines || [];
  $("kap-headlines").innerHTML = headlines.length
    ? `<div class="muted" style="font-weight:600;margin-bottom:4px">Son KAP &amp; Borsa Başlıkları:</div>` + headlines.slice(0, 4).map((h) => `<div style="padding:3px 0;border-top:1px solid var(--border)">• ${h.title}</div>`).join("")
    : "";

  drawPriceChart(candles, r);
  drawRsiChart(candles);
}

function drawPriceChart(candles, report) {
  const canvas = $("price-chart");
  if (!candles || !candles.length) return;
  const { ctx, W, H } = setupRetinaCanvas(canvas, 390);
  const pad = { top: 20, right: 74, bottom: 26, left: 14 };
  const plotW = W - pad.left - pad.right, plotH = H - pad.top - pad.bottom;

  const prices = candles.flatMap((c) => [c.high, c.low, c.ema21, c.ema50]);
  if (report?.trade_plan) prices.push(report.trade_plan.stop_loss, report.trade_plan.take_profit_1);
  const minP = Math.min(...prices) * 0.99, maxP = Math.max(...prices) * 1.01;
  const yOf = (p) => pad.top + ((maxP - p) / Math.max(maxP - minP, 0.01)) * plotH;
  const xStep = plotW / candles.length, xOf = (i) => pad.left + (i + 0.5) * xStep;

  const borderCol = getCssVar("--border"), mutedCol = getCssVar("--text-muted"), buyCol = getCssVar("--buy"), sellCol = getCssVar("--sell");
  ctx.strokeStyle = borderCol; ctx.lineWidth = 1; ctx.font = "11px JetBrains Mono, monospace"; ctx.fillStyle = mutedCol;
  for (let g = 0; g <= 5; g++) {
    const y = pad.top + (plotH * g) / 5, val = maxP - ((maxP - minP) * g) / 5;
    ctx.beginPath(); ctx.moveTo(pad.left, y); ctx.lineTo(W - pad.right, y); ctx.stroke();
    ctx.fillText(val.toFixed(2), W - pad.right + 6, y + 4);
  }

  if (candles[0].span_a !== undefined) {
    ctx.save(); ctx.fillStyle = "rgba(20, 184, 166, 0.09)"; ctx.beginPath();
    candles.forEach((c, i) => (i === 0 ? ctx.moveTo(xOf(i), yOf(c.span_a)) : ctx.lineTo(xOf(i), yOf(c.span_a))));
    for (let i = candles.length - 1; i >= 0; i--) ctx.lineTo(xOf(i), yOf(candles[i].span_b));
    ctx.closePath(); ctx.fill(); ctx.restore();
  }

  if (report?.trade_plan) {
    ctx.save(); ctx.setLineDash([5, 4]);
    [[report.trade_plan.stop_loss, sellCol, "SL"], [report.trade_plan.take_profit_1, buyCol, "TP1"]].forEach(([lvl, col, tag]) => {
      if (lvl < minP || lvl > maxP) return;
      const y = yOf(lvl);
      ctx.strokeStyle = col; ctx.beginPath(); ctx.moveTo(pad.left, y); ctx.lineTo(W - pad.right, y); ctx.stroke();
      ctx.fillStyle = col; ctx.fillText(`${tag} ${lvl.toFixed(2)}`, pad.left + 6, y - 4);
    });
    ctx.restore();
  }

  const bodyW = Math.max(2.5, Math.min(10, xStep * 0.62));
  candles.forEach((c, i) => {
    const x = xOf(i), up = c.close >= c.open;
    ctx.strokeStyle = up ? buyCol : sellCol; ctx.fillStyle = up ? buyCol : sellCol; ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.moveTo(x, yOf(c.high)); ctx.lineTo(x, yOf(c.low)); ctx.stroke();
    const y1 = yOf(Math.max(c.open, c.close)), y2 = yOf(Math.min(c.open, c.close));
    ctx.fillRect(x - bodyW / 2, y1, bodyW, Math.max(1.5, y2 - y1));
  });

  [["ema21", "#3b82f6", 1.5], ["ema50", "#f59e0b", 1.5], ["supertrend", "#14b8a6", 1.3]].forEach(([k, col, w]) => {
    ctx.strokeStyle = col; ctx.lineWidth = w; ctx.beginPath();
    candles.forEach((c, i) => (i === 0 ? ctx.moveTo(xOf(i), yOf(c[k])) : ctx.lineTo(xOf(i), yOf(c[k]))));
    ctx.stroke();
  });

  ctx.fillStyle = mutedCol;
  for (let t = 0; t < 6; t++) {
    const idx = Math.min(candles.length - 1, Math.floor((t * (candles.length - 1)) / 5));
    ctx.fillText(candles[idx].date.slice(0, 10), Math.max(pad.left, xOf(idx) - 32), H - 7);
  }

  canvas.onmousemove = (e) => {
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const idx = Math.floor((mx - pad.left) / xStep);
    const tip = $("chart-tooltip");
    if (idx < 0 || idx >= candles.length) { tip.classList.add("hidden"); return; }
    const c = candles[idx];
    tip.classList.remove("hidden");
    tip.innerHTML = `<strong class="mono">${c.date}</strong> · A:${c.open} Y:${c.high} D:${c.low} <strong>K:${c.close}</strong> · RSI:${c.rsi}`;
  };
  canvas.onmouseleave = () => $("chart-tooltip").classList.add("hidden");
}

function drawRsiChart(candles) {
  const canvas = $("rsi-chart");
  if (!candles || !candles.length) return;
  const { ctx, W, H } = setupRetinaCanvas(canvas, 120);
  const pad = { top: 10, right: 74, bottom: 14, left: 14 };
  const plotW = W - pad.left - pad.right, plotH = H - pad.top - pad.bottom;
  const yOf = (v) => pad.top + ((100 - v) / 100) * plotH;
  const xStep = plotW / candles.length, xOf = (i) => pad.left + (i + 0.5) * xStep;

  ctx.font = "11px JetBrains Mono, monospace";
  [70, 50, 30].forEach((lvl) => {
    const y = yOf(lvl);
    ctx.strokeStyle = getCssVar("--border"); ctx.beginPath(); ctx.moveTo(pad.left, y); ctx.lineTo(W - pad.right, y); ctx.stroke();
    ctx.fillStyle = getCssVar("--text-muted"); ctx.fillText(`RSI ${lvl}`, W - pad.right + 6, y + 4);
  });
  ctx.strokeStyle = getCssVar("--primary"); ctx.lineWidth = 1.6; ctx.beginPath();
  candles.forEach((c, i) => (i === 0 ? ctx.moveTo(xOf(i), yOf(c.rsi)) : ctx.lineTo(xOf(i), yOf(c.rsi))));
  ctx.stroke();
}

$("btn-analyze").addEventListener("click", () => loadAnalysis());
$("analyze-timeframe").addEventListener("change", () => loadAnalysis());
$("analyze-symbol").addEventListener("keydown", (e) => { if (e.key === "Enter") loadAnalysis(); });
$("btn-quick-backtest").addEventListener("click", () => {
  const sym = $("analyze-symbol").value.trim().toUpperCase();
  $("bt-symbol").value = sym; $("wf-symbol").value = sym;
  switchTab("backtest");
  runBacktestUI();
});
$("btn-quick-buy").addEventListener("click", async () => {
  const r = state.activeReport;
  if (!r) return;
  const tp = r.trade_plan;
  const shares = tp.suggested_shares > 0 ? tp.suggested_shares : 10;
  try {
    await api("/api/portfolio/buy", {
      method: "POST",
      body: JSON.stringify({ symbol: r.symbol, shares, price: r.price, stop_loss: tp.stop_loss, tp1: tp.take_profit_1, tp2: tp.take_profit_2, note: `Sinyal: ${r.signal_tr}` }),
    });
    showToast(`${r.symbol} (${shares} lot @ ${fmtTry(r.price)}) sanal portföye eklendi.`);
  } catch (err) {
    showToast(`Alım yapılamadı: ${err.message}`);
  }
});

/* ---------------- BACKTEST, PPF PORTFOLIO, WALK-FORWARD & MONTE CARLO ---------------- */
document.querySelectorAll("[data-bt-mode]").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("[data-bt-mode]").forEach((x) => x.classList.remove("active"));
    btn.classList.add("active");
    const m = btn.dataset.btMode;
    ["single", "portfolio", "walkforward"].forEach((k) => $(`bt-mode-${k}`).classList.toggle("hidden", k !== m));
    $("bt-chart-card").classList.toggle("hidden", m === "walkforward");
  });
});

function renderKpis(kpis) {
  $("bt-kpis").innerHTML = kpis.map(([lbl, val, sub, cls]) => `<div class="kpi-card"><div class="kpi-label">${lbl}</div><div class="kpi-value mono ${cls}">${val}</div><div class="kpi-sub mono">${sub}</div></div>`).join("");
}

async function runBacktestUI() {
  const payload = {
    symbol: $("bt-symbol").value.trim().toUpperCase() || "TUPRS",
    timeframe: $("bt-timeframe").value,
    period: $("bt-period").value,
    initial_capital: Number($("bt-capital").value) || 250000,
    buy_threshold: Number($("bt-threshold").value) || 35,
    use_regime_filter: $("bt-regime").checked,
  };
  $("bt-trades-tbody").innerHTML = `<tr><td colspan="9" class="empty-cell">${payload.symbol} backtest + 1.000 Monte Carlo çalışıyor…</td></tr>`;
  try {
    const { backtest: bt, monte_carlo: mc } = await api("/api/backtest", { method: "POST", body: JSON.stringify(payload) });
    renderKpis([
      ["Strateji Getirisi", fmtPct(bt.total_return_pct), `Bitiş: ${fmtTry(bt.final_equity)}`, bt.total_return_pct >= 0 ? "pos" : "neg"],
      ["Al & Tut (B&H)", fmtPct(bt.buy_and_hold_pct), `CAGR: ${fmtPct(bt.cagr_pct)}`, ""],
      ["Max Drawdown", `${bt.max_drawdown_pct.toFixed(2)}%`, `${bt.bars_tested} bar`, "neg"],
      ["Sharpe / PF", `${bt.sharpe_ratio.toFixed(2)} / ${bt.profit_factor.toFixed(2)}`, `Sortino: ${bt.sortino_ratio.toFixed(2)}`, ""],
      ["Kazanma Oranı", `%${bt.win_rate_pct.toFixed(1)}`, `${bt.total_trades} işlem`, bt.win_rate_pct >= 50 ? "pos" : ""],
      ["Monte Carlo P95 DD", `${mc.p95_worst_max_dd_pct}%`, `Kâr Olasılığı: %${mc.prob_profit_pct}`, "warn"],
    ]);
    $("bt-chart-title").textContent = `${bt.symbol} Sermaye Eğrisi vs Al & Tut`;
    state.lastEquityCurve = bt.equity_curve; state.lastBenchKey = "buy_hold"; state.lastMonteCarlo = mc;
    drawEquityCurve(bt.equity_curve, "buy_hold");
    drawMonteCarloChart(mc);
    $("bt-table-title").textContent = "İşlem Geçmişi";
    $("bt-trade-count").textContent = `${bt.total_trades} işlem`;
    $("bt-thead").innerHTML = `<tr><th>Giriş</th><th>Çıkış</th><th class="num">Giriş ₺</th><th class="num">Çıkış ₺</th><th class="num">Lot</th><th class="num">Net K/Z</th><th class="num">Getiri %</th><th class="num">R</th><th>Neden</th></tr>`;
    $("bt-trades-tbody").innerHTML = bt.trades.map((t) => `<tr><td class="mono">${t.entry_date}</td><td class="mono">${t.exit_date}</td><td class="num">${fmtTry(t.entry_price)}</td><td class="num">${fmtTry(t.exit_price)}</td><td class="num">${t.shares}</td><td class="num ${t.pnl_try >= 0 ? "pos" : "neg"}">${fmtTry(t.pnl_try)}</td><td class="num ${t.pnl_pct >= 0 ? "pos" : "neg"}">${fmtPct(t.pnl_pct)}</td><td class="num">${t.r_multiple}R</td><td>${t.exit_reason}</td></tr>`).join("");
  } catch (err) {
    $("bt-trades-tbody").innerHTML = `<tr><td colspan="9" class="empty-cell neg">Hata: ${err.message}</td></tr>`;
  }
}

async function runPortfolioBacktestUI() {
  $("bt-trades-tbody").innerHTML = `<tr><td colspan="8" class="empty-cell">Çift Strateji + %PPF Portföy simülasyonu çalışıyor…</td></tr>`;
  try {
    const { portfolio_backtest: p } = await api("/api/backtest/portfolio", {
      method: "POST",
      body: JSON.stringify({
        universe: $("pbt-universe").value,
        period: $("pbt-period").value,
        max_positions: Number($("pbt-maxpos").value) || 6,
        max_sector_pct: Number($("pbt-sector").value) || 30,
        buy_threshold: Number($("pbt-threshold").value) || 42,
        annual_ppf_rate_pct: Number($("pbt-ppf").value) || 42,
        enable_mean_reversion: $("pbt-mr").checked,
      }),
    });
    const mc = p.monte_carlo || {};
    renderKpis([
      ["Portföy Getirisi", fmtPct(p.total_return_pct), `Bitiş: ${fmtTry(p.final_equity)}`, p.total_return_pct >= 0 ? "pos" : "neg"],
      ["XU100 vs Alfa", fmtPct(p.xu100_return_pct), `Alfa: ${fmtPct(p.alpha_vs_xu100_pct)}`, p.alpha_vs_xu100_pct >= 0 ? "pos" : "neg"],
      ["Nakit PPF Geliri", fmtTry(p.ppf_interest_earned_try), `Yıllık %${$("pbt-ppf").value}`, "pos"],
      ["Max DD / Sharpe", `${p.max_drawdown_pct.toFixed(2)}% / ${p.sharpe_ratio.toFixed(2)}`, `CAGR: ${fmtPct(p.cagr_pct)}`, ""],
      ["Çift Strateji", `${p.total_trades} işlem`, `Trend ${p.trend_trades} · Tepki ${p.mean_reversion_trades}`, ""],
      ["Monte Carlo P95 DD", `${mc.p95_worst_max_dd_pct ?? "—"}%`, `Risk of Ruin: %${mc.prob_ruin_25dd_pct ?? "—"}`, "warn"],
    ]);
    $("bt-chart-title").textContent = `${p.universe_name.toUpperCase()} Çift Strateji + PPF vs XU100`;
    state.lastEquityCurve = p.equity_curve; state.lastBenchKey = "xu100"; state.lastMonteCarlo = mc;
    drawEquityCurve(p.equity_curve, "xu100");
    drawMonteCarloChart(mc);
    $("bt-table-title").textContent = "Son Portföy İşlemleri";
    $("bt-trade-count").textContent = `${p.total_trades} toplam işlem`;
    $("bt-thead").innerHTML = `<tr><th>Sembol</th><th>Giriş</th><th>Çıkış</th><th class="num">Giriş ₺</th><th class="num">Çıkış ₺</th><th class="num">Lot</th><th class="num">Net K/Z</th><th>Neden</th></tr>`;
    $("bt-trades-tbody").innerHTML = p.trades.slice(-30).reverse().map((t) => `<tr><td><strong>${t.symbol}</strong></td><td class="mono">${t.entry_date}</td><td class="mono">${t.exit_date}</td><td class="num">${fmtTry(t.entry_price)}</td><td class="num">${fmtTry(t.exit_price)}</td><td class="num">${t.shares}</td><td class="num ${t.pnl_try >= 0 ? "pos" : "neg"}">${fmtTry(t.pnl_try)} (${fmtPct(t.pnl_pct)})</td><td>${t.exit_reason}</td></tr>`).join("");
  } catch (err) {
    showToast(`Portföy backtest hatası: ${err.message}`);
  }
}

async function runWalkForwardUI() {
  $("bt-trades-tbody").innerHTML = `<tr><td colspan="8" class="empty-cell">Walk-Forward IS/OOS doğrulaması çalışıyor…</td></tr>`;
  try {
    const { walk_forward: wf } = await api("/api/backtest/walk-forward", {
      method: "POST",
      body: JSON.stringify({ symbol: $("wf-symbol").value.trim().toUpperCase() || "ASELS", period: $("wf-period").value, n_folds: Number($("wf-folds").value) || 3 }),
    });
    renderKpis([
      ["Bileşik OOS Getiri", fmtPct(wf.compounded_oos_return_pct), `B&H: ${fmtPct(wf.compounded_bh_return_pct)}`, wf.compounded_oos_return_pct >= 0 ? "pos" : "neg"],
      ["Ort. In-Sample", fmtPct(wf.avg_is_return_pct), "Eğitim dilimleri", ""],
      ["Ort. Out-of-Sample", fmtPct(wf.avg_oos_return_pct), "Görülmemiş test", wf.avg_oos_return_pct >= 0 ? "pos" : "neg"],
      ["OOS Verimlilik", `${wf.oos_efficiency_ratio.toFixed(2)}`, wf.overfitting_risk_tr, wf.oos_efficiency_ratio >= 0.5 ? "pos" : "neg"],
    ]);
    $("bt-table-title").textContent = `${wf.symbol} Walk-Forward Dilim Sonuçları`;
    $("bt-trade-count").textContent = `${wf.folds_count} dilim`;
    $("bt-thead").innerHTML = `<tr><th>Dilim</th><th>Eğitim (IS)</th><th>Test (OOS)</th><th class="num">Seçilen Eşik</th><th class="num">IS Getiri</th><th class="num">OOS Getiri</th><th class="num">OOS Sharpe</th><th class="num">OOS WR</th></tr>`;
    $("bt-trades-tbody").innerHTML = wf.folds.map((f) => `<tr><td>#${f.fold}</td><td class="mono">${f.is_start} → ${f.is_end}</td><td class="mono">${f.oos_start} → ${f.oos_end}</td><td class="num">≥ ${f.best_buy_threshold}</td><td class="num">${fmtPct(f.is_return_pct)}</td><td class="num ${f.oos_return_pct >= 0 ? "pos" : "neg"}">${fmtPct(f.oos_return_pct)}</td><td class="num">${f.oos_sharpe.toFixed(2)}</td><td class="num">%${f.oos_win_rate_pct}</td></tr>`).join("");
  } catch (err) {
    showToast(`Walk-Forward hatası: ${err.message}`);
  }
}

function drawEquityCurve(curve, benchKey) {
  const canvas = $("equity-chart");
  if (!curve || !curve.length) return;
  const { ctx, W, H } = setupRetinaCanvas(canvas, 290);
  const pad = { top: 18, right: 82, bottom: 26, left: 14 };
  const plotW = W - pad.left - pad.right, plotH = H - pad.top - pad.bottom;
  const vals = curve.flatMap((p) => [p.equity, p[benchKey]]);
  const minV = Math.min(...vals) * 0.98, maxV = Math.max(...vals) * 1.02;
  const yOf = (v) => pad.top + ((maxV - v) / Math.max(maxV - minV, 1)) * plotH;
  const xOf = (i) => pad.left + (i / Math.max(curve.length - 1, 1)) * plotW;

  ctx.font = "11px JetBrains Mono, monospace";
  for (let g = 0; g <= 4; g++) {
    const y = pad.top + (plotH * g) / 4, v = maxV - ((maxV - minV) * g) / 4;
    ctx.strokeStyle = getCssVar("--border"); ctx.beginPath(); ctx.moveTo(pad.left, y); ctx.lineTo(W - pad.right, y); ctx.stroke();
    ctx.fillStyle = getCssVar("--text-muted"); ctx.fillText("₺" + Math.round(v).toLocaleString("tr-TR"), W - pad.right + 6, y + 4);
  }
  ctx.strokeStyle = "#f59e0b"; ctx.lineWidth = 1.6; ctx.beginPath();
  curve.forEach((p, i) => (i === 0 ? ctx.moveTo(xOf(i), yOf(p[benchKey])) : ctx.lineTo(xOf(i), yOf(p[benchKey]))));
  ctx.stroke();

  ctx.strokeStyle = getCssVar("--buy"); ctx.lineWidth = 2.2; ctx.beginPath();
  curve.forEach((p, i) => (i === 0 ? ctx.moveTo(xOf(i), yOf(p.equity)) : ctx.lineTo(xOf(i), yOf(p.equity))));
  ctx.stroke();

  ctx.fillStyle = getCssVar("--text-muted");
  for (let t = 0; t < 5; t++) {
    const idx = Math.floor((t * (curve.length - 1)) / 4);
    ctx.fillText(curve[idx].date, Math.max(pad.left, xOf(idx) - 30), H - 7);
  }
}

function drawMonteCarloChart(mc) {
  const canvas = $("mc-chart");
  const bands = mc?.percentile_bands || [];
  if (!bands.length) return;
  $("mc-summary").textContent = `Medyan ₺${Math.round(mc.median_final_equity).toLocaleString("tr-TR")} · P95 DD ${mc.p95_worst_max_dd_pct}%`;
  const { ctx, W, H } = setupRetinaCanvas(canvas, 290);
  const pad = { top: 18, right: 76, bottom: 26, left: 14 };
  const plotW = W - pad.left - pad.right, plotH = H - pad.top - pad.bottom;
  const vals = bands.flatMap((b) => [b.p5, b.p95]);
  const minV = Math.min(...vals) * 0.96, maxV = Math.max(...vals) * 1.04;
  const yOf = (v) => pad.top + ((maxV - v) / Math.max(maxV - minV, 1)) * plotH;
  const xOf = (i) => pad.left + (i / Math.max(bands.length - 1, 1)) * plotW;

  ctx.font = "11px JetBrains Mono, monospace";
  for (let g = 0; g <= 4; g++) {
    const y = pad.top + (plotH * g) / 4, v = maxV - ((maxV - minV) * g) / 4;
    ctx.strokeStyle = getCssVar("--border"); ctx.beginPath(); ctx.moveTo(pad.left, y); ctx.lineTo(W - pad.right, y); ctx.stroke();
    ctx.fillStyle = getCssVar("--text-muted"); ctx.fillText("₺" + Math.round(v / 1000) + "k", W - pad.right + 6, y + 4);
  }
  ctx.fillStyle = "rgba(59, 130, 246, 0.16)";
  ctx.beginPath();
  bands.forEach((b, i) => (i === 0 ? ctx.moveTo(xOf(i), yOf(b.p95)) : ctx.lineTo(xOf(i), yOf(b.p95))));
  for (let i = bands.length - 1; i >= 0; i--) ctx.lineTo(xOf(i), yOf(bands[i].p5));
  ctx.closePath(); ctx.fill();

  [["p95", getCssVar("--buy"), 1.5], ["p50", getCssVar("--primary"), 2.2], ["p5", getCssVar("--sell"), 1.5]].forEach(([k, col, w]) => {
    ctx.strokeStyle = col; ctx.lineWidth = w; ctx.beginPath();
    bands.forEach((b, i) => (i === 0 ? ctx.moveTo(xOf(i), yOf(b[k])) : ctx.lineTo(xOf(i), yOf(b[k]))));
    ctx.stroke();
  });
}

$("btn-run-backtest").addEventListener("click", runBacktestUI);
$("btn-run-pbt").addEventListener("click", runPortfolioBacktestUI);
$("btn-run-wf").addEventListener("click", runWalkForwardUI);

/* ---------------- PORTFOLIO & CORRELATION ---------------- */
async function loadPortfolio() {
  try {
    const pf = await api("/api/portfolio");
    state.portfolio = pf;
    $("pf-kpis").innerHTML = [
      ["Toplam Varlık", fmtTry(pf.total_equity), `Başlangıç: ${fmtTry(pf.initial_capital)}`, ""],
      ["Toplam K/Z", fmtTry(pf.total_pnl), fmtPct(pf.total_pnl_pct), pf.total_pnl >= 0 ? "pos" : "neg"],
      ["Kullanılabilir Nakit", fmtTry(pf.cash), `Hisse Değeri: ${fmtTry(pf.market_value)}`, ""],
      ["Açık / Realize K/Z", fmtTry(pf.unrealized_pnl), `Realize: ${fmtTry(pf.realized_pnl)}`, pf.unrealized_pnl >= 0 ? "pos" : "neg"],
    ].map(([l, v, s, c]) => `<div class="kpi-card"><div class="kpi-label">${l}</div><div class="kpi-value mono ${c}">${v}</div><div class="kpi-sub mono">${s}</div></div>`).join("");

    $("pf-pos-limit").textContent = `${pf.open_position_count} / ${pf.max_open_positions} pozisyon`;
    $("pf-positions-tbody").innerHTML = pf.positions.length
      ? pf.positions.map((p) => `<tr><td><div class="sym-cell"><span class="sym-code">${p.symbol}</span><span class="sym-meta">${p.sector}</span></div></td><td class="num">${p.shares}</td><td class="num">${fmtTry(p.avg_entry)}</td><td class="num">${fmtTry(p.last_price)}</td><td class="num ${p.unrealized_pnl >= 0 ? "pos" : "neg"}">${fmtTry(p.unrealized_pnl)} (${fmtPct(p.unrealized_pnl_pct)})</td><td class="num"><span class="neg">${fmtTry(p.stop_loss)}</span> / <span class="pos">${fmtTry(p.tp1)}</span></td><td><button class="btn btn-sell" onclick="sellPosition('${p.symbol}', ${p.last_price})">Sat</button></td></tr>`).join("")
      : `<tr><td colspan="7" class="empty-cell">Açık pozisyon bulunmuyor.</td></tr>`;

    const secEntries = Object.entries(pf.sector_allocation_pct || {});
    $("pf-sectors").innerHTML = secEntries.length
      ? secEntries.map(([sec, pct]) => `<div class="pillar-row"><span>${sec}</span><div class="pillar-track"><div class="pillar-fill" style="width:${Math.min(100, (pct / 30) * 100)}%;background:${pct > 25 ? "var(--hold)" : "var(--primary)"}"></div></div><span class="mono" style="text-align:right">%${pct}</span></div>`).join("")
      : `<p class="muted">Portföy %100 nakitte.</p>`;

    $("pf-history-tbody").innerHTML = pf.history.length
      ? pf.history.map((h) => `<tr><td class="mono">${h.executed_at.slice(0, 16).replace("T", " ")}</td><td><strong>${h.symbol}</strong></td><td><span class="signal-pill ${h.side === "BUY" ? "sig-BUY" : "sig-SELL"}">${h.side === "BUY" ? "ALIŞ" : "SATIŞ"}</span></td><td class="num">${h.shares}</td><td class="num">${fmtTry(h.price)}</td><td class="num">${fmtTry(h.commission)}</td><td class="num ${h.realized_pnl >= 0 ? "pos" : "neg"}">${h.side === "SELL" ? fmtTry(h.realized_pnl) : "—"}</td><td>${h.reason}</td></tr>`).join("")
      : `<tr><td colspan="8" class="empty-cell">İşlem geçmişi boş.</td></tr>`;
  } catch (err) {
    showToast(`Portföy yüklenemedi: ${err.message}`);
  }
}

window.sellPosition = async function (symbol, price) {
  await api("/api/portfolio/sell", { method: "POST", body: JSON.stringify({ symbol, price, reason: "MANUAL_SELL" }) });
  showToast(`${symbol} kapatıldı.`);
  loadPortfolio();
};

$("btn-pf-refresh").addEventListener("click", async () => {
  const out = await api("/api/portfolio/refresh?auto_execute=true", { method: "POST" });
  loadPortfolio();
  showToast(out.events.length ? out.events.join(" | ") : "Fiyatlar güncellendi.");
});

$("btn-pf-reset").addEventListener("click", async () => {
  if (!confirm("Sanal portföy sıfırlansın mı?")) return;
  await api("/api/portfolio/reset", { method: "POST", body: JSON.stringify({ initial_capital: 250000 }) });
  loadPortfolio();
  showToast("Sanal portföy sıfırlandı.");
});

$("btn-run-corr").addEventListener("click", async () => {
  $("corr-matrix-wrap").innerHTML = `<p class="muted">Korelasyon hesaplanıyor…</p>`;
  try {
    const res = await api(`/api/correlation?symbols=${encodeURIComponent($("corr-symbols").value)}`);
    const syms = res.symbols || [], mat = res.matrix || {};
    let html = `<table class="corr-table mono"><thead><tr><th>60g</th>${syms.map((s) => `<th>${s}</th>`).join("")}</tr></thead><tbody>`;
    syms.forEach((r) => {
      html += `<tr><th style="text-align:left">${r}</th>`;
      syms.forEach((c) => {
        const v = mat[r]?.[c] ?? 0;
        const cls = r === c ? "muted" : v >= 0.78 ? "neg" : v >= 0.5 ? "warn" : "pos";
        html += `<td class="${cls}">${v.toFixed(2)}</td>`;
      });
      html += `</tr>`;
    });
    $("corr-matrix-wrap").innerHTML = html + `</tbody></table>`;
  } catch (err) {
    $("corr-matrix-wrap").innerHTML = `<p class="neg">Hata: ${err.message}</p>`;
  }
});

/* ---------------- TELEGRAM & EOD ---------------- */
async function runTgCmd(cmdStr) {
  const cmd = (cmdStr || $("tg-cmd-input").value || "/yardim").trim();
  $("tg-cmd-input").value = cmd;
  $("tg-cmd-out").textContent = "Komut çalıştırılıyor…";
  try {
    const data = await api("/api/telegram/command", { method: "POST", body: JSON.stringify({ command: cmd }) });
    $("tg-cmd-out").innerHTML = data.reply_html.replace(/\n/g, "<br>");
  } catch (err) {
    $("tg-cmd-out").textContent = `Hata: ${err.message}`;
  }
}

$("btn-tg-cmd").addEventListener("click", () => runTgCmd());
$("tg-cmd-input").addEventListener("keydown", (e) => { if (e.key === "Enter") runTgCmd(); });
document.querySelectorAll(".tg-quick").forEach((b) => b.addEventListener("click", () => runTgCmd(b.dataset.cmd)));

$("btn-gen-eod").addEventListener("click", async () => {
  $("eod-preview-box").textContent = "18:15 TRT Gün Sonu Raporu hazırlanıyor…";
  try {
    const eod = await api("/api/report/eod?universe=bist30");
    $("eod-preview-box").innerHTML = eod.telegram_html.replace(/\n/g, "<br>");
  } catch (err) {
    $("eod-preview-box").textContent = `Hata: ${err.message}`;
  }
});

async function triggerTelegram(dryRun) {
  const data = await api("/api/telegram/test", {
    method: "POST",
    body: JSON.stringify({ symbol: $("tg-symbol").value.trim().toUpperCase() || "THYAO", bot_token: $("tg-token").value.trim() || null, chat_id: $("tg-chat").value.trim() || null, dry_run: dryRun }),
  });
  $("tg-preview-box").innerHTML = data.message_html.replace(/\n/g, "<br>");
  $("tg-status").textContent = data.delivery.sent ? "✅ Gönderildi." : `ℹ️ ${data.delivery.reason || "Önizleme"}`;
}
$("btn-tg-preview").addEventListener("click", () => triggerTelegram(true));
$("btn-tg-send").addEventListener("click", () => triggerTelegram(false));

/* ---------------- SETTINGS & BROKERS ---------------- */
async function loadSettings() {
  const { settings: s } = await api("/api/settings");
  $("set-risk").value = s.risk_per_trade_pct;
  $("set-maxpospct").value = s.max_position_pct;
  $("set-maxopen").value = s.max_open_positions;
  $("set-maxsec").value = s.max_sector_pct;
  $("set-atrmult").value = s.atr_stop_multiplier;
  $("set-tp1").value = s.tp1_r_multiple;
  $("set-w-trend").value = s.weight_trend;
  $("set-w-mom").value = s.weight_momentum;
  $("set-w-vol").value = s.weight_volume;
  $("set-w-struct").value = s.weight_structure;
  $("set-w-rs").value = s.weight_relative_strength;
  $("set-maxpe").value = s.max_pe_ratio;
  $("set-ichi").checked = s.enable_ichimoku_bonus;
  $("set-div").checked = s.enable_divergence_bonus;
  $("set-vbts").checked = s.enable_vbts_guard;
  $("set-fund").checked = s.enable_fundamental_filter;
}

$("btn-settings-save").addEventListener("click", async () => {
  await api("/api/settings", {
    method: "PUT",
    body: JSON.stringify({
      risk_per_trade_pct: Number($("set-risk").value),
      max_position_pct: Number($("set-maxpospct").value),
      max_open_positions: Number($("set-maxopen").value),
      max_sector_pct: Number($("set-maxsec").value),
      atr_stop_multiplier: Number($("set-atrmult").value),
      tp1_r_multiple: Number($("set-tp1").value),
      weight_trend: Number($("set-w-trend").value),
      weight_momentum: Number($("set-w-mom").value),
      weight_volume: Number($("set-w-vol").value),
      weight_structure: Number($("set-w-struct").value),
      weight_relative_strength: Number($("set-w-rs").value),
      max_pe_ratio: Number($("set-maxpe").value),
      enable_ichimoku_bonus: $("set-ichi").checked,
      enable_divergence_bonus: $("set-div").checked,
      enable_vbts_guard: $("set-vbts").checked,
      enable_fundamental_filter: $("set-fund").checked,
    }),
  });
  showToast("Strateji & risk ayarları kaydedildi.");
});

$("btn-settings-reset").addEventListener("click", async () => {
  await api("/api/settings/reset", { method: "POST" });
  await loadSettings();
  showToast("Ayarlar varsayılana sıfırlandı.");
});

async function loadBrokers() {
  const data = await api("/api/brokers");
  $("brokers-list").innerHTML = data.brokers
    .map(
      (b) => `
      <div class="kv-item">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px">
          <strong>${b.title}</strong>
          <span class="signal-pill ${b.configured ? "sig-BUY" : "sig-HOLD"}">${b.configured ? "HAZIR" : "YAPILANDIRMA"}</span>
        </div>
        <div class="muted" style="font-size:12px">${b.notes}</div>
        ${b.required_env && b.required_env.length ? `<div class="mono" style="font-size:11px;margin-top:4px">ENV: ${b.required_env.join(", ")}</div>` : ""}
      </div>
    `
    )
    .join("");
}

window.addEventListener("resize", () => {
  if ($("tab-analyzer").classList.contains("active") && state.activeCandles.length) {
    drawPriceChart(state.activeCandles, state.activeReport);
    drawRsiChart(state.activeCandles);
  }
  if ($("tab-backtest").classList.contains("active")) {
    if (state.lastEquityCurve) drawEquityCurve(state.lastEquityCurve, state.lastBenchKey);
    if (state.lastMonteCarlo) drawMonteCarloChart(state.lastMonteCarlo);
  }
});

/* ---------------- INIT ---------------- */
loadAllBistScreener(false);
loadAnalysis("THYAO");
