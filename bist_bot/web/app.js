/* BIST Quant — Clean Mobile-First & Telegram Mini App Frontend */

if (window.Telegram && window.Telegram.WebApp) {
  try {
    window.Telegram.WebApp.ready();
    window.Telegram.WebApp.expand();
  } catch (_) {}
}

const state = {
  view: "market",
  tool: "sectors",
  ccy: "TRY",
  quickFilter: "ALL",
  market: "ALL",
  sector: "ALL",
  sort: "score_desc",
  page: 1,
  pageSize: 40,
  usdtry: 51.04,
  items: [],
  sectors: [],
  regime: null,
  activeTf: "1d",
  activeReport: null,
  activeCandles: [],
  lastCurve: null,
  lastBenchKey: "buy_hold",
  lastMc: null,
};

const $ = (id) => document.getElementById(id);

function fmtTry(v) {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return "₺" + Number(v).toLocaleString("tr-TR", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}

function fmtUsd(v) {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return "$" + Number(v).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 3 });
}

function fmtPx(tryVal, usdVal) {
  return state.ccy === "USD" ? fmtUsd(usdVal ?? tryVal / Math.max(state.usdtry, 0.1)) : fmtTry(tryVal);
}

function fmtPct(v, d = 2) {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  const n = Number(v);
  return `${n >= 0 ? "+" : ""}${n.toFixed(d)}%`;
}

function css(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

function toast(msg) {
  const el = document.createElement("div");
  el.className = "toast";
  el.textContent = msg;
  $("toast-container").appendChild(el);
  setTimeout(() => el.remove(), 3000);
}

async function api(url, opts = {}) {
  const res = await fetch(url, { headers: { "Content-Type": "application/json" }, ...opts });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
  return data;
}

function retinaCanvas(canvas, cssH) {
  const dpr = Math.max(1, window.devicePixelRatio || 1);
  const cssW = Math.max(280, canvas.parentElement?.clientWidth || 640);
  canvas.style.width = `${cssW}px`;
  canvas.style.height = `${cssH}px`;
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, W: cssW, H: cssH };
}

/* ---------------- NAVIGATION & THEME ---------------- */
window.switchView = function (view) {
  state.view = view;
  document.querySelectorAll("[data-view]").forEach((b) => b.classList.toggle("active", b.dataset.view === view));
  document.querySelectorAll(".view-panel").forEach((p) => p.classList.toggle("active", p.id === `view-${view}`));
  window.scrollTo({ top: 0, behavior: "instant" });

  if (view === "portfolio") loadPortfolio();
  if (view === "tools") {
    renderSectors();
    if (state.tool === "settings") loadSettings();
  }
  if (view === "analyze" && state.activeCandles.length) {
    drawPriceChart(state.activeCandles, state.activeReport);
    drawRsiChart(state.activeCandles);
  }
};

document.querySelectorAll("[data-view]").forEach((b) => b.addEventListener("click", () => switchView(b.dataset.view)));

document.querySelectorAll(".tool-tab").forEach((b) => {
  b.addEventListener("click", () => {
    state.tool = b.dataset.tool;
    document.querySelectorAll(".tool-tab").forEach((x) => x.classList.toggle("active", x.dataset.tool === state.tool));
    document.querySelectorAll(".tool-pane").forEach((p) => p.classList.toggle("hidden", p.id !== `tool-${state.tool}`));
    if (state.tool === "sectors") renderSectors();
    if (state.tool === "settings") loadSettings();
    if (state.tool === "backtest" && state.lastCurve) {
      drawEquityCurve(state.lastCurve, state.lastBenchKey);
      if (state.lastMc) drawMcChart(state.lastMc);
    }
  });
});

$("theme-toggle").addEventListener("click", () => {
  const root = document.documentElement;
  const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
  root.setAttribute("data-theme", next);
  $("theme-toggle").textContent = next === "dark" ? "☀️" : "🌙";
  if (state.view === "analyze" && state.activeCandles.length) {
    drawPriceChart(state.activeCandles, state.activeReport);
    drawRsiChart(state.activeCandles);
  }
  if (state.view === "tools" && state.tool === "backtest" && state.lastCurve) {
    drawEquityCurve(state.lastCurve, state.lastBenchKey);
    if (state.lastMc) drawMcChart(state.lastMc);
  }
});

document.querySelectorAll("[data-ccy]").forEach((b) => {
  b.addEventListener("click", () => {
    state.ccy = b.dataset.ccy;
    document.querySelectorAll("[data-ccy]").forEach((x) => x.classList.toggle("active", x.dataset.ccy === state.ccy));
    $("th-px").textContent = `Fiyat (${state.ccy === "USD" ? "$" : "₺"})`;
    renderHighlights();
    renderMarketList();
  });
});

/* ---------------- VIEW 1: PİYASA (ALL 649 BIST) ---------------- */
async function loadMarket(refresh = false) {
  $("mobile-stock-list").innerHTML = `<div class="empty-msg">649 Borsa İstanbul hissesi yükleniyor…</div>`;
  try {
    const data = await api(`/api/screener/all?refresh=${refresh}`);
    state.items = data.items || [];
    state.sectors = data.sectors || [];
    state.regime = data.regime;
    state.usdtry = data.usdtry_rate || 51.04;

    $("hdr-count").textContent = data.total_count;
    $("bist-symbol-list").innerHTML = state.items.map((x) => `<option value="${x.symbol}">${x.name} (${x.submarket_tr})</option>`).join("");

    const reg = data.regime;
    if (reg) {
      $("m-xu").textContent = Number(reg.xu100_close).toLocaleString("tr-TR", { minimumFractionDigits: 2 });
      const chg = $("m-xu-chg");
      chg.textContent = fmtPct(reg.xu100_change_pct);
      chg.className = `pulse-chg mono ${reg.xu100_change_pct >= 0 ? "pos" : "neg"}`;
      $("m-fx").textContent = `· Dolar ₺${Number(state.usdtry).toFixed(2)}`;
      const pill = $("m-regime");
      pill.textContent = reg.label_tr;
      pill.className = `regime-pill ${reg.state}`;
    }

    const fb = data.full_breadth;
    if (fb) {
      const tot = Math.max(1, fb.total);
      const u = (fb.advancing / tot) * 100, f = (fb.unchanged / tot) * 100, d = Math.max(0, 100 - u - f);
      $("m-breadth-bar").innerHTML = `<div class="b-up" style="width:${u}%"></div><div class="b-flat" style="width:${f}%"></div><div class="b-down" style="width:${d}%"></div>`;
      $("m-breadth-txt").textContent = `+${fb.advancing} Yükselen · -${fb.declining} Düşen · EMA50+ %${fb.pct_above_ema50}`;
      $("m-rsi").textContent = `RSI ${fb.avg_rsi}`;
    }

    const c = data.counts || {};
    $("qc-all").textContent = data.total_count;
    $("qc-buy").textContent = (c.STRONG_BUY || 0) + (c.BUY || 0);
    $("qc-mr").textContent = c.MEAN_REVERSION || 0;

    const secSel = $("f-sector");
    const prev = secSel.value;
    secSel.innerHTML = `<option value="ALL">Tüm Sektörler (${state.items.length})</option>` +
      state.sectors.map((s) => `<option value="${s.sector}">${s.sector} (${s.count})</option>`).join("");
    if (state.sectors.some((s) => s.sector === prev)) secSel.value = prev;

    renderHighlights();
    renderMarketList();
    if (state.view === "tools" && state.tool === "sectors") renderSectors();
  } catch (err) {
    $("mobile-stock-list").innerHTML = `<div class="empty-msg neg">Yükleme hatası: ${err.message}</div>`;
  }
}

function renderHighlights() {
  const q = $("q-search").value.trim();
  const show = !q && state.quickFilter === "ALL" && state.market === "ALL" && state.sector === "ALL";
  $("highlights-wrap").classList.toggle("hidden", !show);
  if (!show || !state.items.length) return;

  const buys = state.items.filter((x) => x.signal === "STRONG_BUY" || x.signal === "BUY").slice(0, 5);
  const mrs = state.items
    .filter((x) => x.mean_reversion?.triggered && !buys.some((b) => b.symbol === x.symbol))
    .sort((a, b) => b.mean_reversion.score - a.mean_reversion.score)
    .slice(0, 5);
  const picks = [...buys, ...mrs].slice(0, 8);

  $("hl-strip").innerHTML = picks
    .map((x) => {
      const isBuy = x.signal === "STRONG_BUY" || x.signal === "BUY";
      const badge = isBuy
        ? `<span class="sig-badge sig-${x.signal}">${x.signal_tr}</span>`
        : `<span class="mr-badge">⚡ Tepki ${x.mean_reversion.score}</span>`;
      return `
        <div class="hl-card" onclick="openStock('${x.symbol}')">
          <div class="hl-top"><span class="hl-sym">${x.symbol}</span>${badge}</div>
          <div class="hl-px mono">${fmtPx(x.price, x.price_usd)} <span class="${x.change_pct >= 0 ? "pos" : "neg"}" style="font-size:12px">${fmtPct(x.change_pct, 1)}</span></div>
          <div class="hl-sub">SL ${fmtTry(x.trade_plan?.stop_loss)} · TP ${fmtTry(x.trade_plan?.take_profit_1)}</div>
        </div>
      `;
    })
    .join("");
}

function getFilteredStocks() {
  const q = $("q-search").value.trim().toLowerCase();
  const list = state.items.filter((x) => {
    if (state.quickFilter === "BUY" && !(x.signal === "BUY" || x.signal === "STRONG_BUY")) return false;
    if (state.quickFilter === "MR" && !x.mean_reversion?.triggered) return false;
    if (state.quickFilter === "BIST30" && !x.is_bist30) return false;
    if (state.quickFilter === "BIST100" && !x.is_bist100) return false;
    if (state.quickFilter === "BYF" && x.submarket !== "BYF") return false;
    if (state.quickFilter === "SAFE" && (x.safety_risk || x.submarket === "WL" || x.submarket === "PMTP")) return false;

    if (state.market === "YIP_POIP" && !(x.submarket === "WL" || x.submarket === "PMTP")) return false;
    else if (state.market !== "ALL" && state.market !== "YIP_POIP" && x.submarket !== state.market) return false;

    if (state.sector !== "ALL" && x.sector !== state.sector) return false;
    if (q && !x.symbol.toLowerCase().includes(q) && !x.name.toLowerCase().includes(q)) return false;
    return true;
  });

  if (state.sort === "score_desc") list.sort((a, b) => b.composite_score - a.composite_score);
  else if (state.sort === "mr_desc") list.sort((a, b) => (b.mean_reversion?.score || 0) - (a.mean_reversion?.score || 0));
  else if (state.sort === "chg_desc") list.sort((a, b) => b.change_pct - a.change_pct);
  else if (state.sort === "chg_asc") list.sort((a, b) => a.change_pct - b.change_pct);
  else if (state.sort === "rsi_asc") list.sort((a, b) => a.rsi - b.rsi);
  else if (state.sort === "sym_asc") list.sort((a, b) => a.symbol.localeCompare(b.symbol, "tr"));

  return list;
}

function renderMarketList() {
  const rows = getFilteredStocks();
  const total = rows.length;
  const pages = Math.max(1, Math.ceil(total / state.pageSize));
  state.page = Math.min(state.page, pages);
  const start = (state.page - 1) * state.pageSize;
  const slice = rows.slice(start, start + state.pageSize);

  $("pager-info").textContent = `${total ? start + 1 : 0}–${start + slice.length} / ${total} hisse`;
  $("pg-num").textContent = `${state.page} / ${pages}`;
  $("pg-prev").disabled = state.page <= 1;
  $("pg-next").disabled = state.page >= pages;

  if (!slice.length) {
    $("mobile-stock-list").innerHTML = `<div class="empty-msg">Aramanıza uygun hisse bulunamadı.</div>`;
    $("desktop-stock-body").innerHTML = `<tr><td colspan="7" class="empty-msg">Aramanıza uygun hisse bulunamadı.</td></tr>`;
    return;
  }

  // Mobile clean cards (zero horizontal scroll!)
  $("mobile-stock-list").innerHTML = slice
    .map((x) => {
      const mr = x.mean_reversion || {};
      const tp = x.trade_plan || {};
      const tag = x.is_bist30 ? `<span class="mini-tag">BIST 30</span>` : x.submarket === "WL" || x.submarket === "PMTP" ? `<span class="mini-tag mini-tag-warn">${x.submarket_tr}</span>` : `<span class="mini-tag">${x.submarket_tr}</span>`;
      const mrPill = mr.triggered ? `<span class="mr-badge">⚡ Tepki ${mr.score}</span>` : "";
      return `
        <div class="stock-row-card" onclick="openStock('${x.symbol}')">
          <div class="src-main">
            <div class="src-left">
              <div class="src-sym-line"><span class="src-sym">${x.symbol}</span>${tag}</div>
              <div class="src-name">${x.name}</div>
            </div>
            <div class="src-right mono">
              <div class="src-price">${fmtPx(x.price, x.price_usd)}</div>
              <div class="src-chg ${x.change_pct >= 0 ? "pos" : "neg"}">${fmtPct(x.change_pct)}</div>
            </div>
          </div>
          <div class="src-foot">
            <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap">
              <span class="sig-badge sig-${x.signal}">${x.signal_tr}</span>
              ${mrPill}
              <span class="mono">Skor ${x.composite_score >= 0 ? "+" : ""}${x.composite_score.toFixed(0)}</span>
            </div>
            <span class="mono">SL ${fmtTry(tp.stop_loss)} · H1 ${fmtTry(tp.take_profit_1)} · H2 ${fmtTry(tp.take_profit_2)}</span>
          </div>
        </div>
      `;
    })
    .join("");

  // Desktop clean 7-column table
  $("desktop-stock-body").innerHTML = slice
    .map((x) => {
      const mr = x.mean_reversion || {};
      const tp = x.trade_plan || {};
      const mrTxt = mr.triggered ? `<span class="mr-badge">⚡ ${mr.score}</span> · RSI ${x.rsi.toFixed(0)}` : `RSI ${x.rsi.toFixed(1)}`;
      return `
        <tr onclick="openStock('${x.symbol}')">
          <td>
            <div style="font-weight:700">${x.symbol} <span class="mini-tag" style="margin-left:4px">${x.is_bist30 ? "BIST 30" : x.submarket_tr}</span></div>
            <div class="muted" style="font-size:12px;max-width:240px;overflow:hidden;text-overflow:ellipsis">${x.name} · ${x.sector}</div>
          </td>
          <td><span class="sig-badge sig-${x.signal}">${x.signal_tr}</span></td>
          <td class="num ${x.composite_score >= 35 ? "pos" : x.composite_score <= -30 ? "neg" : ""}">${x.composite_score >= 0 ? "+" : ""}${x.composite_score.toFixed(1)}</td>
          <td class="num" style="font-weight:700">${fmtPx(x.price, x.price_usd)}</td>
          <td class="num ${x.change_pct >= 0 ? "pos" : "neg"}">${fmtPct(x.change_pct)}</td>
          <td class="num">${mrTxt}</td>
          <td class="num"><span class="neg">${fmtTry(tp.stop_loss)}</span> · <span class="pos">${fmtTry(tp.take_profit_1)}</span> / <span class="pos">${fmtTry(tp.take_profit_2)}</span></td>
        </tr>
      `;
    })
    .join("");
}

document.querySelectorAll("[data-qf]").forEach((c) => {
  c.addEventListener("click", () => {
    document.querySelectorAll("[data-qf]").forEach((x) => x.classList.remove("active"));
    c.classList.add("active");
    state.quickFilter = c.dataset.qf;
    state.page = 1;
    renderHighlights();
    renderMarketList();
  });
});

$("q-search").addEventListener("input", () => { state.page = 1; renderHighlights(); renderMarketList(); });
$("btn-toggle-filters").addEventListener("click", () => $("filter-drawer").classList.toggle("hidden"));
$("btn-refresh").addEventListener("click", () => loadMarket(true));
$("f-market").addEventListener("change", (e) => { state.market = e.target.value; state.page = 1; renderHighlights(); renderMarketList(); });
$("f-sector").addEventListener("change", (e) => { state.sector = e.target.value; state.page = 1; renderHighlights(); renderMarketList(); });
$("f-sort").addEventListener("change", (e) => { state.sort = e.target.value; state.page = 1; renderMarketList(); });
$("f-pagesize").addEventListener("change", (e) => { state.pageSize = Number(e.target.value); state.page = 1; renderMarketList(); });
$("pg-prev").addEventListener("click", () => { if (state.page > 1) { state.page--; renderMarketList(); window.scrollTo({ top: 0, behavior: "smooth" }); } });
$("pg-next").addEventListener("click", () => { state.page++; renderMarketList(); window.scrollTo({ top: 0, behavior: "smooth" }); });

$("btn-clear-filters").addEventListener("click", () => {
  state.quickFilter = "ALL"; state.market = "ALL"; state.sector = "ALL"; state.sort = "score_desc"; state.page = 1;
  $("q-search").value = ""; $("f-market").value = "ALL"; $("f-sector").value = "ALL"; $("f-sort").value = "score_desc";
  document.querySelectorAll("[data-qf]").forEach((x) => x.classList.toggle("active", x.dataset.qf === "ALL"));
  renderHighlights();
  renderMarketList();
});

$("btn-sync-cat").addEventListener("click", async () => {
  try {
    const r = await api("/api/universe/sync", { method: "POST" });
    toast(`Katalog güncellendi: ${r.total_stocks} BIST enstrümanı`);
    loadMarket(true);
  } catch (err) {
    toast(`Hata: ${err.message}`);
  }
});

/* ---------------- VIEW 2: ANALİZ ---------------- */
function renderPlanBoxes(tp, sr, mr) {
  const srLine = [
    sr?.nearest_support ? `Destek: <strong>${fmtTry(sr.nearest_support)}</strong>` : null,
    sr?.nearest_resistance ? `Direnç: <strong>${fmtTry(sr.nearest_resistance)}</strong>` : null,
    mr?.target_mean_price ? `⚡ Tepki Hedefi: <strong>${fmtTry(mr.target_mean_price)}</strong>` : null,
  ].filter(Boolean).join(" · ");

  $("an-plan-trio").innerHTML = `
    <div class="plan-box">
      <div class="plan-box-lbl">Stop-Loss</div>
      <div class="plan-box-val mono neg">${fmtTry(tp.stop_loss)}</div>
      <div class="plan-box-sub mono">-%${tp.stop_distance_pct ?? "—"}</div>
    </div>
    <div class="plan-box">
      <div class="plan-box-lbl">Hedef 1 (2R)</div>
      <div class="plan-box-val mono pos">${fmtTry(tp.take_profit_1)}</div>
      <div class="plan-box-sub mono">+%${tp.tp1_gain_pct ?? "—"}</div>
    </div>
    <div class="plan-box">
      <div class="plan-box-lbl">Hedef 2 (3.5R)</div>
      <div class="plan-box-val mono pos">${fmtTry(tp.take_profit_2)}</div>
      <div class="plan-box-sub mono">+%${tp.tp2_gain_pct ?? "—"}</div>
    </div>
    <div class="plan-box">
      <div class="plan-box-lbl">Önerilen Lot</div>
      <div class="plan-box-val mono">${(tp.suggested_shares ?? 0).toLocaleString("tr-TR")} adet</div>
      <div class="plan-box-sub mono">${tp.position_value_try ? fmtTry(tp.position_value_try) : "ATR Risk Planı"}</div>
    </div>
  ` + (srLine ? `<div class="sr-strip mono" style="grid-column:1/-1">${srLine}</div>` : "");
}

window.openStock = function (sym) {
  $("an-sym-input").value = sym;
  switchView("analyze");
  // Instant prefill from 649 screener cache while full candles + ML + KAP load
  const cached = state.items.find((x) => x.symbol === sym);
  if (cached) {
    $("an-title").textContent = `${cached.symbol} — ${cached.name}`;
    const sig = $("an-sig");
    sig.textContent = cached.signal_tr;
    sig.className = `sig-badge sig-${cached.signal}`;
    $("an-sub").textContent = `${cached.sector} · ${cached.submarket_tr} · Detaylı grafik ve ML yükleniyor…`;
    $("an-px").textContent = fmtTry(cached.price);
    $("an-chg").textContent = `${fmtPct(cached.change_pct)} · $${cached.price_usd}`;
    $("an-chg").className = `mono ${cached.change_pct >= 0 ? "pos" : "neg"}`;
    if (cached.trade_plan) renderPlanBoxes(cached.trade_plan, null, cached.mean_reversion);
  }
  loadAnalysis(sym);
};

async function loadAnalysis(symbol) {
  const sym = (symbol || $("an-sym-input").value || "THYAO").trim().toUpperCase();
  try {
    const data = await api(`/api/analyze/${sym}?timeframe=${state.activeTf}`);
    state.activeReport = data.report;
    state.activeCandles = data.candles || [];
    renderAnalysis(data.report, state.activeCandles);
  } catch (err) {
    $("an-sub").textContent = `Hata: ${err.message}`;
    toast(`Analiz alınamadı: ${err.message}`);
  }
}

function renderAnalysis(r, candles) {
  $("an-title").textContent = `${r.symbol} — ${r.name}`;
  const sig = $("an-sig");
  sig.textContent = r.signal_tr;
  sig.className = `sig-badge sig-${r.signal}`;
  $("an-sub").textContent = `${r.sector} · ${r.timeframe.toUpperCase()} · ${r.as_of}`;
  $("an-px").textContent = fmtTry(r.price);
  const chg = $("an-chg");
  const usdPx = r.usd_analysis?.price_usd ? ` · $${r.usd_analysis.price_usd}` : "";
  chg.textContent = `${fmtPct(r.change_pct)}${usdPx}`;
  chg.className = `mono ${r.change_pct >= 0 ? "pos" : "neg"}`;

  const tp = r.trade_plan;
  $("an-lot-meta").textContent = `Risk: ${fmtTry(tp.max_risk_try)} · Pozisyon: ${fmtTry(tp.position_value_try)}`;
  renderPlanBoxes(tp, r.support_resistance, r.mean_reversion);

  $("an-score-big").textContent = `${r.composite_score >= 0 ? "+" : ""}${r.composite_score.toFixed(1)} / 100`;
  $("an-score-big").className = `mono ${r.composite_score >= 35 ? "pos" : r.composite_score <= -30 ? "neg" : ""}`;

  const pillars = [
    ["Trend", r.pillars.trend],
    ["Momentum", r.pillars.momentum],
    ["Hacim", r.pillars.volume],
    ["Yapı", r.pillars.structure],
    ["XU100 Gücü", r.pillars.relative_strength],
  ];
  $("an-pillars").innerHTML = pillars
    .map(([lbl, val]) => {
      const pct = Math.max(4, Math.min(100, (val + 100) / 2));
      const col = val >= 20 ? "var(--buy)" : val <= -20 ? "var(--sell)" : "var(--hold)";
      return `<div class="pillar-row"><span>${lbl}</span><div class="pillar-track"><div class="pillar-fill" style="width:${pct}%;background:${col}"></div></div><span class="mono" style="text-align:right">${val >= 0 ? "+" : ""}${val.toFixed(0)}</span></div>`;
    })
    .join("");

  const f = r.fundamentals || {}, usd = r.usd_analysis || {}, ml = r.ml_meta || {}, mr = r.mean_reversion || {}, g = r.safety_guard || {}, kap = r.kap_catalysts || {};
  $("an-intel-grid").innerHTML = `
    <div class="kv-tile"><span>Tepki Sinyali (MR)</span><strong class="mono">${mr.score ?? 0}/100 (${mr.triggered ? "⚡ TEPKİ AL" : "Yok"})</strong></div>
    <div class="kv-tile"><span>Yapay Zekâ (ML) TP1</span><strong class="mono ${ml.passed_filter ? "pos" : "warn"}">${ml.win_probability_pct != null ? "%" + ml.win_probability_pct : "—"}</strong></div>
    <div class="kv-tile"><span>1Y USD Reel Getiri</span><strong class="mono ${(usd.change_1y_usd_pct ?? 0) >= 0 ? "pos" : "neg"}">${usd.change_1y_usd_pct != null ? fmtPct(usd.change_1y_usd_pct, 1) : "—"}</strong></div>
    <div class="kv-tile"><span>Temel Not · F/K</span><strong class="mono">${f.grade || "—"} · ${f.pe_ratio ?? "—"}x</strong></div>
    <div class="kv-tile"><span>PD/DD · ROE</span><strong class="mono">${f.pb_ratio ?? "—"} · ${f.roe_pct != null ? "%" + f.roe_pct : "—"}</strong></div>
    <div class="kv-tile"><span>VBTS / Güvenlik</span><strong class="mono ${g.vbts_risk || kap.has_vbts_news ? "neg" : "pos"}">${g.vbts_risk ? "RİSKLİ" : "TEMİZ"}</strong></div>
  `;

  $("an-reasons").innerHTML = (r.reasons?.length ? r.reasons : ["Belirgin yükseliş tetikleyicisi oluşmadı."]).map((x) => `<li>${x}</li>`).join("");
  $("an-warnings").innerHTML = (r.warnings || []).map((x) => `<li>${x}</li>`).join("");
  const news = kap.headlines || [];
  $("an-kap").innerHTML = news.length
    ? `<div style="font-weight:700;margin-bottom:4px">Son KAP / Haberler:</div>` + news.slice(0, 4).map((h) => `<div style="padding:4px 0;border-top:1px solid var(--border)">• ${h.title}</div>`).join("")
    : "";

  drawPriceChart(candles, r);
  drawRsiChart(candles);
}

function drawPriceChart(candles, report) {
  if (!candles?.length) return;
  const cv = $("price-chart");
  const { ctx, W, H } = retinaCanvas(cv, 270);
  const pad = { t: 18, r: 62, b: 22, l: 10 }, pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
  const vals = candles.flatMap((c) => [c.high, c.low, c.ema21, c.ema50]);
  if (report?.trade_plan) vals.push(report.trade_plan.stop_loss, report.trade_plan.take_profit_1, report.trade_plan.take_profit_2);
  const minP = Math.min(...vals) * 0.99, maxP = Math.max(...vals) * 1.01;
  const yOf = (p) => pad.t + ((maxP - p) / Math.max(maxP - minP, 0.01)) * ph;
  const step = pw / candles.length, xOf = (i) => pad.l + (i + 0.5) * step;

  const border = css("--border"), muted = css("--text-muted"), buy = css("--buy"), sell = css("--sell");
  ctx.font = "11px JetBrains Mono, monospace";
  for (let g = 0; g <= 4; g++) {
    const y = pad.t + (ph * g) / 4, v = maxP - ((maxP - minP) * g) / 4;
    ctx.strokeStyle = border; ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
    ctx.fillStyle = muted; ctx.fillText(v.toFixed(2), W - pad.r + 5, y + 4);
  }

  if (report?.trade_plan) {
    ctx.save(); ctx.setLineDash([4, 4]);
    [
      [report.trade_plan.stop_loss, sell, "SL"],
      [report.trade_plan.take_profit_1, buy, "H1"],
      [report.trade_plan.take_profit_2, "#14b8a6", "H2"],
    ].forEach(([lvl, col, tag]) => {
      if (!lvl || lvl < minP || lvl > maxP) return;
      const y = yOf(lvl);
      ctx.strokeStyle = col; ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
      ctx.fillStyle = col; ctx.fillText(`${tag} ${lvl.toFixed(2)}`, pad.l + 4, y - 4);
    });
    ctx.restore();
  }

  const bw = Math.max(2, Math.min(8, step * 0.6));
  candles.forEach((c, i) => {
    const x = xOf(i), up = c.close >= c.open;
    ctx.strokeStyle = up ? buy : sell; ctx.fillStyle = up ? buy : sell; ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.moveTo(x, yOf(c.high)); ctx.lineTo(x, yOf(c.low)); ctx.stroke();
    const y1 = yOf(Math.max(c.open, c.close)), y2 = yOf(Math.min(c.open, c.close));
    ctx.fillRect(x - bw / 2, y1, bw, Math.max(1.5, y2 - y1));
  });

  [["ema21", "#38bdf8", 1.5], ["ema50", "#f59e0b", 1.4]].forEach(([k, col, w]) => {
    ctx.strokeStyle = col; ctx.lineWidth = w; ctx.beginPath();
    candles.forEach((c, i) => (i === 0 ? ctx.moveTo(xOf(i), yOf(c[k])) : ctx.lineTo(xOf(i), yOf(c[k]))));
    ctx.stroke();
  });

  ctx.fillStyle = muted;
  for (let t = 0; t < 4; t++) {
    const idx = Math.min(candles.length - 1, Math.floor((t * (candles.length - 1)) / 3));
    ctx.fillText(candles[idx].date.slice(5, 10), Math.max(pad.l, xOf(idx) - 16), H - 5);
  }

  cv.onmousemove = (e) => {
    const rect = cv.getBoundingClientRect();
    const idx = Math.floor((e.clientX - rect.left - pad.l) / step);
    const tip = $("chart-tip");
    if (idx < 0 || idx >= candles.length) { tip.classList.add("hidden"); return; }
    const c = candles[idx];
    tip.classList.remove("hidden");
    tip.textContent = `${c.date.slice(0, 10)} · K:${c.close} · RSI:${c.rsi}`;
  };
  cv.onmouseleave = () => $("chart-tip").classList.add("hidden");
}

function drawRsiChart(candles) {
  if (!candles?.length) return;
  const { ctx, W, H } = retinaCanvas($("rsi-chart"), 86);
  const pad = { t: 8, r: 62, b: 10, l: 10 }, pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
  const yOf = (v) => pad.t + ((100 - v) / 100) * ph;
  const xOf = (i) => pad.l + ((i + 0.5) * pw) / candles.length;

  ctx.font = "10.5px JetBrains Mono, monospace";
  [70, 30].forEach((lvl) => {
    const y = yOf(lvl);
    ctx.strokeStyle = css("--border"); ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
    ctx.fillStyle = css("--text-muted"); ctx.fillText(`RSI ${lvl}`, W - pad.r + 5, y + 3);
  });
  ctx.strokeStyle = css("--primary"); ctx.lineWidth = 1.6; ctx.beginPath();
  candles.forEach((c, i) => (i === 0 ? ctx.moveTo(xOf(i), yOf(c.rsi)) : ctx.lineTo(xOf(i), yOf(c.rsi))));
  ctx.stroke();
}

$("btn-an-go").addEventListener("click", () => loadAnalysis());
$("an-sym-input").addEventListener("keydown", (e) => { if (e.key === "Enter") loadAnalysis(); });
document.querySelectorAll(".an-tf").forEach((b) => {
  b.addEventListener("click", () => {
    state.activeTf = b.dataset.tf;
    document.querySelectorAll(".an-tf").forEach((x) => x.classList.toggle("active", x.dataset.tf === state.activeTf));
    loadAnalysis();
  });
});

$("btn-an-buy").addEventListener("click", async () => {
  const r = state.activeReport;
  if (!r) return;
  const tp = r.trade_plan;
  const shares = Math.max(1, tp.suggested_shares || 10);
  try {
    await api("/api/portfolio/buy", {
      method: "POST",
      body: JSON.stringify({ symbol: r.symbol, shares, price: r.price, stop_loss: tp.stop_loss, tp1: tp.take_profit_1, tp2: tp.take_profit_2, note: r.signal_tr }),
    });
    toast(`${r.symbol} (${shares} lot) sanal portföye eklendi`);
  } catch (err) {
    toast(`Alım hatası: ${err.message}`);
  }
});

$("btn-an-bt").addEventListener("click", () => {
  const sym = $("an-sym-input").value.trim().toUpperCase() || "TUPRS";
  $("bt-sym").value = sym; $("wf-sym").value = sym;
  switchView("tools");
  document.querySelector('[data-tool="backtest"]').click();
  runSingleBt();
});

/* ---------------- VIEW 3: PORTFÖY ---------------- */
async function loadPortfolio() {
  try {
    const pf = await api("/api/portfolio");
    $("pf-equity").textContent = fmtTry(pf.total_equity);
    $("pf-limit").textContent = `${pf.open_position_count} / ${pf.max_open_positions} pozisyon`;
    const pnl = $("pf-pnl");
    pnl.textContent = `${fmtTry(pf.total_pnl)} (${fmtPct(pf.total_pnl_pct)})`;
    pnl.className = `mono ${pf.total_pnl >= 0 ? "pos" : "neg"}`;

    $("pf-sub-grid").innerHTML = `
      <div class="kv-tile"><span>Nakit</span><strong class="mono">${fmtTry(pf.cash)}</strong></div>
      <div class="kv-tile"><span>Hisse Değeri</span><strong class="mono">${fmtTry(pf.market_value)}</strong></div>
    `;

    $("pf-pos-list").innerHTML = pf.positions.length
      ? pf.positions
          .map(
            (p) => `
          <div class="stock-row-card" style="cursor:default">
            <div class="src-main">
              <div class="src-left" onclick="openStock('${p.symbol}')" style="cursor:pointer">
                <div class="src-sym-line"><span class="src-sym">${p.symbol}</span><span class="mini-tag">${p.shares} lot</span></div>
                <div class="src-name">Maliyet ${fmtTry(p.avg_entry)} · SL ${fmtTry(p.stop_loss)}</div>
              </div>
              <div class="src-right mono">
                <div class="src-price">${fmtTry(p.last_price)}</div>
                <div class="src-chg ${p.unrealized_pnl >= 0 ? "pos" : "neg"}">${fmtPct(p.unrealized_pnl_pct)}</div>
              </div>
            </div>
            <div class="src-foot">
              <span class="mono ${p.unrealized_pnl >= 0 ? "pos" : "neg"}">K/Z: ${fmtTry(p.unrealized_pnl)}</span>
              <button class="btn btn-danger-soft" onclick="sellPos('${p.symbol}', ${p.last_price})">Pozisyonu Kapat</button>
            </div>
          </div>`
          )
          .join("")
      : `<div class="empty-msg">Açık pozisyon yok. Piyasadan hisse seçip Sanal Portföye ekleyebilirsiniz.</div>`;

    $("pf-hist-list").innerHTML = pf.history.length
      ? pf.history
          .slice(0, 20)
          .map((h) => `<div style="display:flex;justify-content:space-between;padding:7px 0;border-bottom:1px solid var(--border);font-size:12.5px"><span><strong>${h.symbol}</strong> · ${h.side === "BUY" ? "ALIŞ" : "SATIŞ"} (${h.shares} lot)</span><span class="mono ${h.realized_pnl >= 0 ? "pos" : "neg"}">${fmtTry(h.price)}${h.side === "SELL" ? " · " + fmtTry(h.realized_pnl) : ""}</span></div>`)
          .join("")
      : `<div class="empty-msg">Henüz işlem yapılmadı.</div>`;
  } catch (err) {
    toast(`Portföy hatası: ${err.message}`);
  }
}

window.sellPos = async function (sym, px) {
  await api("/api/portfolio/sell", { method: "POST", body: JSON.stringify({ symbol: sym, price: px, reason: "MANUAL_SELL" }) });
  toast(`${sym} kapatıldı`);
  loadPortfolio();
};

$("btn-pf-refresh").addEventListener("click", async () => {
  const out = await api("/api/portfolio/refresh?auto_execute=true", { method: "POST" });
  loadPortfolio();
  toast(out.events.length ? out.events.join(" | ") : "Fiyatlar güncellendi");
});

$("btn-pf-reset").addEventListener("click", async () => {
  if (!confirm("Sanal portföy sıfırlansın mı?")) return;
  await api("/api/portfolio/reset", { method: "POST", body: JSON.stringify({ initial_capital: 250000 }) });
  loadPortfolio();
  toast("Portföy sıfırlandı");
});

/* ---------------- VIEW 4: ARAÇLAR ---------------- */
function renderSectors() {
  if (!state.sectors.length) return;
  $("sector-grid").innerHTML = state.sectors
    .map((s) => {
      const up = Math.round((s.advancing / Math.max(1, s.count)) * 100);
      return `
        <div class="sector-card" onclick="pickSector('${s.sector.replace(/'/g, "\\'")}')">
          <div style="display:flex;justify-content:space-between;gap:6px;font-weight:700;font-size:13px">
            <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${s.sector}</span>
            <span class="mini-tag mono">${s.count}</span>
          </div>
          <div class="mono ${s.avg_change_pct >= 0 ? "pos" : "neg"}" style="font-size:16px;font-weight:700;margin:6px 0">${fmtPct(s.avg_change_pct)}</div>
          <div class="breadth-track"><div class="b-up" style="width:${up}%"></div><div class="b-down" style="width:${100 - up}%"></div></div>
          <div class="muted mono" style="font-size:11px;margin-top:6px">Lider: ${s.top_symbol} (${fmtPct(s.top_change_pct, 1)})</div>
        </div>
      `;
    })
    .join("");
}

window.pickSector = function (sec) {
  state.sector = sec;
  $("f-sector").value = sec;
  state.page = 1;
  switchView("market");
  renderHighlights();
  renderMarketList();
};

document.querySelectorAll(".bt-mode").forEach((b) => {
  b.addEventListener("click", () => {
    const m = b.dataset.bt;
    document.querySelectorAll(".bt-mode").forEach((x) => x.classList.toggle("active", x.dataset.bt === m));
    ["single", "portfolio", "walkforward"].forEach((k) => $(`bt-form-${k}`).classList.toggle("hidden", k !== m));
  });
});

function showBtKpis(list) {
  $("bt-kpis").innerHTML = list.map(([l, v, s, c]) => `<div class="kpi-tile"><span>${l}</span><strong class="mono ${c}">${v}</strong><small class="mono">${s}</small></div>`).join("");
}

async function runSingleBt() {
  $("bt-kpis").innerHTML = `<div class="empty-msg">Test çalışıyor…</div>`;
  try {
    const { backtest: bt, monte_carlo: mc } = await api("/api/backtest", {
      method: "POST",
      body: JSON.stringify({ symbol: $("bt-sym").value.trim().toUpperCase() || "TUPRS", period: $("bt-per").value, initial_capital: Number($("bt-cap").value) || 250000 }),
    });
    showBtKpis([
      ["Strateji", fmtPct(bt.total_return_pct), fmtTry(bt.final_equity), bt.total_return_pct >= 0 ? "pos" : "neg"],
      ["Al & Tut", fmtPct(bt.buy_and_hold_pct), `Sharpe ${bt.sharpe_ratio.toFixed(2)}`, ""],
      ["Max Düşüş", `${bt.max_drawdown_pct.toFixed(1)}%`, `${bt.total_trades} işlem`, "neg"],
      ["MC P95 DD", `${mc.p95_worst_max_dd_pct}%`, `Kâr Olas. %${mc.prob_profit_pct}`, "warn"],
    ]);
    $("bt-charts-wrap").classList.remove("hidden");
    $("bt-chart-lbl").textContent = `${bt.symbol} Strateji vs Al & Tut`;
    state.lastCurve = bt.equity_curve; state.lastBenchKey = "buy_hold"; state.lastMc = mc;
    drawEquityCurve(bt.equity_curve, "buy_hold");
    drawMcChart(mc);
  } catch (err) {
    $("bt-kpis").innerHTML = `<div class="empty-msg neg">Hata: ${err.message}</div>`;
  }
}

async function runPortBt() {
  $("bt-kpis").innerHTML = `<div class="empty-msg">PPF Portföy testi çalışıyor (10-15 sn)…</div>`;
  try {
    const { portfolio_backtest: p } = await api("/api/backtest/portfolio", {
      method: "POST",
      body: JSON.stringify({ universe: $("pbt-u").value, period: $("pbt-p").value, annual_ppf_rate_pct: Number($("pbt-ppf").value) || 42 }),
    });
    showBtKpis([
      ["Portföy", fmtPct(p.total_return_pct), fmtTry(p.final_equity), p.total_return_pct >= 0 ? "pos" : "neg"],
      ["XU100 / Alfa", fmtPct(p.xu100_return_pct), `Alfa ${fmtPct(p.alpha_vs_xu100_pct)}`, p.alpha_vs_xu100_pct >= 0 ? "pos" : "neg"],
      ["PPF Geliri", fmtTry(p.ppf_interest_earned_try), `Sharpe ${p.sharpe_ratio.toFixed(2)}`, "pos"],
      ["Max Düşüş", `${p.max_drawdown_pct.toFixed(1)}%`, `${p.total_trades} işlem`, "neg"],
    ]);
    $("bt-charts-wrap").classList.remove("hidden");
    $("bt-chart-lbl").textContent = `Çift Strateji + PPF vs XU100`;
    state.lastCurve = p.equity_curve; state.lastBenchKey = "xu100"; state.lastMc = p.monte_carlo;
    drawEquityCurve(p.equity_curve, "xu100");
    drawMcChart(p.monte_carlo);
  } catch (err) {
    $("bt-kpis").innerHTML = `<div class="empty-msg neg">Hata: ${err.message}</div>`;
  }
}

async function runWfBt() {
  $("bt-kpis").innerHTML = `<div class="empty-msg">Walk-Forward çalışıyor…</div>`;
  try {
    const { walk_forward: wf } = await api("/api/backtest/walk-forward", {
      method: "POST",
      body: JSON.stringify({ symbol: $("wf-sym").value.trim().toUpperCase() || "ASELS", period: $("wf-p").value, n_folds: 3 }),
    });
    $("bt-charts-wrap").classList.add("hidden");
    showBtKpis([
      ["Bileşik OOS", fmtPct(wf.compounded_oos_return_pct), `B&H ${fmtPct(wf.compounded_bh_return_pct)}`, wf.compounded_oos_return_pct >= 0 ? "pos" : "neg"],
      ["Ort. Eğitim", fmtPct(wf.avg_is_return_pct), `${wf.folds_count} dilim`, ""],
      ["Ort. Test", fmtPct(wf.avg_oos_return_pct), "Görülmemiş veri", wf.avg_oos_return_pct >= 0 ? "pos" : "neg"],
      ["Verimlilik", `${wf.oos_efficiency_ratio.toFixed(2)}`, wf.overfitting_risk_tr, wf.oos_efficiency_ratio >= 0.5 ? "pos" : "warn"],
    ]);
  } catch (err) {
    $("bt-kpis").innerHTML = `<div class="empty-msg neg">Hata: ${err.message}</div>`;
  }
}

function drawEquityCurve(curve, bKey) {
  if (!curve?.length) return;
  const { ctx, W, H } = retinaCanvas($("equity-chart"), 220);
  const pad = { t: 14, r: 68, b: 20, l: 10 }, pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
  const vals = curve.flatMap((p) => [p.equity, p[bKey]]);
  const minV = Math.min(...vals) * 0.98, maxV = Math.max(...vals) * 1.02;
  const yOf = (v) => pad.t + ((maxV - v) / Math.max(maxV - minV, 1)) * ph;
  const xOf = (i) => pad.l + (i / Math.max(curve.length - 1, 1)) * pw;

  ctx.font = "10.5px JetBrains Mono, monospace";
  for (let g = 0; g <= 3; g++) {
    const y = pad.t + (ph * g) / 3, v = maxV - ((maxV - minV) * g) / 3;
    ctx.strokeStyle = css("--border"); ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
    ctx.fillStyle = css("--text-muted"); ctx.fillText("₺" + Math.round(v / 1000) + "k", W - pad.r + 5, y + 4);
  }
  ctx.strokeStyle = "#f59e0b"; ctx.lineWidth = 1.6; ctx.beginPath();
  curve.forEach((p, i) => (i === 0 ? ctx.moveTo(xOf(i), yOf(p[bKey])) : ctx.lineTo(xOf(i), yOf(p[bKey])))); ctx.stroke();
  ctx.strokeStyle = css("--buy"); ctx.lineWidth = 2.2; ctx.beginPath();
  curve.forEach((p, i) => (i === 0 ? ctx.moveTo(xOf(i), yOf(p.equity)) : ctx.lineTo(xOf(i), yOf(p.equity)))); ctx.stroke();
}

function drawMcChart(mc) {
  const bands = mc?.percentile_bands || [];
  if (!bands.length) return;
  $("mc-lbl").textContent = `Medyan ₺${Math.round(mc.median_final_equity / 1000)}k · P95 DD ${mc.p95_worst_max_dd_pct}%`;
  const { ctx, W, H } = retinaCanvas($("mc-chart"), 200);
  const pad = { t: 12, r: 62, b: 18, l: 10 }, pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
  const vals = bands.flatMap((b) => [b.p5, b.p95]);
  const minV = Math.min(...vals) * 0.96, maxV = Math.max(...vals) * 1.04;
  const yOf = (v) => pad.t + ((maxV - v) / Math.max(maxV - minV, 1)) * ph;
  const xOf = (i) => pad.l + (i / Math.max(bands.length - 1, 1)) * pw;

  ctx.font = "10.5px JetBrains Mono, monospace";
  for (let g = 0; g <= 3; g++) {
    const y = pad.t + (ph * g) / 3, v = maxV - ((maxV - minV) * g) / 3;
    ctx.strokeStyle = css("--border"); ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
    ctx.fillStyle = css("--text-muted"); ctx.fillText("₺" + Math.round(v / 1000) + "k", W - pad.r + 5, y + 4);
  }
  ctx.fillStyle = "rgba(56, 189, 248, 0.16)";
  ctx.beginPath();
  bands.forEach((b, i) => (i === 0 ? ctx.moveTo(xOf(i), yOf(b.p95)) : ctx.lineTo(xOf(i), yOf(b.p95))));
  for (let i = bands.length - 1; i >= 0; i--) ctx.lineTo(xOf(i), yOf(bands[i].p5));
  ctx.closePath(); ctx.fill();
  [["p95", css("--buy"), 1.5], ["p50", css("--primary"), 2], ["p5", css("--sell"), 1.5]].forEach(([k, col, w]) => {
    ctx.strokeStyle = col; ctx.lineWidth = w; ctx.beginPath();
    bands.forEach((b, i) => (i === 0 ? ctx.moveTo(xOf(i), yOf(b[k])) : ctx.lineTo(xOf(i), yOf(b[k]))));
    ctx.stroke();
  });
}

$("btn-run-bt").addEventListener("click", runSingleBt);
$("btn-run-pbt").addEventListener("click", runPortBt);
$("btn-run-wf").addEventListener("click", runWfBt);

$("btn-corr").addEventListener("click", async () => {
  $("corr-out").innerHTML = `<div class="empty-msg">Hesaplanıyor…</div>`;
  try {
    const res = await api(`/api/correlation?symbols=${encodeURIComponent($("corr-syms").value)}`);
    const syms = res.symbols || [], mat = res.matrix || {};
    let html = `<table class="corr-tbl mono"><thead><tr><th>60g</th>${syms.map((s) => `<th>${s}</th>`).join("")}</tr></thead><tbody>`;
    syms.forEach((r) => {
      html += `<tr><th style="text-align:left">${r}</th>`;
      syms.forEach((c) => {
        const v = mat[r]?.[c] ?? 0;
        const cls = r === c ? "muted" : v >= 0.78 ? "neg" : v >= 0.5 ? "warn" : "pos";
        html += `<td class="${cls}">${v.toFixed(2)}</td>`;
      });
      html += `</tr>`;
    });
    $("corr-out").innerHTML = html + `</tbody></table>`;
  } catch (err) {
    $("corr-out").innerHTML = `<div class="empty-msg neg">Hata: ${err.message}</div>`;
  }
});

async function loadSettings() {
  try {
    const { settings: s } = await api("/api/settings");
    $("s-risk").value = s.risk_per_trade_pct;
    $("s-maxp").value = s.max_position_pct;
    $("s-maxo").value = s.max_open_positions;
    $("s-atr").value = s.atr_stop_multiplier;
  } catch (_) {}
}

$("btn-save-set").addEventListener("click", async () => {
  await api("/api/settings", {
    method: "PUT",
    body: JSON.stringify({
      risk_per_trade_pct: Number($("s-risk").value),
      max_position_pct: Number($("s-maxp").value),
      max_open_positions: Number($("s-maxo").value),
      atr_stop_multiplier: Number($("s-atr").value),
    }),
  });
  toast("Ayarlar kaydedildi");
});

$("btn-tg-run").addEventListener("click", async () => {
  $("tg-out").textContent = "Çalıştırılıyor…";
  try {
    const d = await api("/api/telegram/command", { method: "POST", body: JSON.stringify({ command: $("tg-cmd").value || "/tum" }) });
    $("tg-out").innerHTML = d.reply_html.replace(/\n/g, "<br>");
  } catch (err) {
    $("tg-out").textContent = `Hata: ${err.message}`;
  }
});

$("btn-eod-now").addEventListener("click", async () => {
  $("tg-out").textContent = "Gün sonu raporu hazırlanıyor…";
  try {
    const eod = await api("/api/report/eod?universe=bist30");
    $("tg-out").innerHTML = eod.telegram_html.replace(/\n/g, "<br>");
  } catch (err) {
    $("tg-out").textContent = `Hata: ${err.message}`;
  }
});

window.addEventListener("resize", () => {
  if (state.view === "analyze" && state.activeCandles.length) {
    drawPriceChart(state.activeCandles, state.activeReport);
    drawRsiChart(state.activeCandles);
  }
});

/* ---------------- INIT ---------------- */
loadMarket(false);
loadAnalysis("THYAO");
