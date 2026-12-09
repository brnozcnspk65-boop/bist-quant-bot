/* BIST Quant Terminal v3.8 — High-FPS Mobile & Desktop WebApp */
(() => {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  const CACHE_KEY = "bistq_mkt_v38";
  const CACHE_TTL_MS = 10 * 60 * 1000;
  const ANALYZE_TTL_MS = 90 * 1000;
  const BATCH_SIZE = 30;
  const AVATAR_COLORS = [
    "#0ea5e9", "#6366f1", "#10b981", "#f59e0b",
    "#ec4899", "#8b5cf6", "#14b8a6", "#f97316",
    "#3b82f6", "#22c55e"
  ];

  const mqDesktop = window.matchMedia("(min-width: 768px)");

  const state = {
    view: "market",
    ccy: localStorage.getItem("bistq_ccy") === "USD" ? "USD" : "TRY",
    theme: "dark",
    marketData: null,
    items: [],
    itemMap: new Map(),
    filtered: [],
    renderedCount: 0,
    isDesktop: mqDesktop.matches,
    qf: "ALL",
    fMarket: "ALL",
    fSector: "ALL",
    fSort: "score_desc",
    search: "",
    filtersOpen: false,
    activeSymbol: "THYAO",
    activeTf: "1d",
    analyzeCache: new Map(),
    activeReport: null,
    activeRegime: null,
    activeCandles: [],
    selectedCap: Number(localStorage.getItem("bistq_cap")) || 100000,
    portfolio: null,
    activeTool: "sectors",
    activeBtMode: "single",
    settings: null,
    isRefreshing: false,
    btLastEquity: null,
    btLastMc: null,
    chartGeom: null,
    scrubIdx: -1,
    scrubRaf: 0
  };

  /* -------------------- Utilities -------------------- */

  function esc(v) {
    if (v === null || v === undefined) return "";
    return String(v)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function num(v, fallback = null) {
    const n = Number(v);
    return Number.isFinite(n) ? n : fallback;
  }

  function fmtNum(v, dec = 2) {
    const n = num(v);
    if (n === null) return "—";
    return n.toLocaleString("tr-TR", {
      minimumFractionDigits: dec,
      maximumFractionDigits: dec
    });
  }

  function fmtInt(v) {
    const n = num(v);
    if (n === null) return "—";
    return Math.round(n).toLocaleString("tr-TR");
  }

  function toActiveCcy(priceTry, priceUsd) {
    const pTry = num(priceTry);
    if (state.ccy === "USD") {
      const pUsd = num(priceUsd);
      if (pUsd !== null && pUsd > 0) return pUsd;
      const fx = num(state.marketData?.usdtry_rate, 0);
      if (pTry !== null && fx > 0) return pTry / fx;
      return null;
    }
    return pTry;
  }

  function fmtPx(priceTry, priceUsd = null) {
    const val = toActiveCcy(priceTry, priceUsd);
    if (val === null) return "—";
    const sym = state.ccy === "USD" ? "$" : "₺";
    const dec = val >= 1000 ? 1 : 2;
    return `${sym}${fmtNum(val, dec)}`;
  }

  function fmtMoney(amountTry, compact = false) {
    let val = num(amountTry);
    if (val === null) return "—";
    let prefix = "₺";
    if (state.ccy === "USD") {
      const fx = num(state.marketData?.usdtry_rate, 0);
      if (fx > 0) {
        val = val / fx;
        prefix = "$";
      }
    }
    const abs = Math.abs(val);
    const sign = val < 0 ? "-" : "";
    if (compact) {
      if (abs >= 1e9) return `${sign}${prefix}${fmtNum(abs / 1e9, 2)}Mr`;
      if (abs >= 1e6) return `${sign}${prefix}${fmtNum(abs / 1e6, 2)}Mn`;
      if (abs >= 1e3) return `${sign}${prefix}${fmtNum(abs / 1e3, 1)}B`;
    }
    return `${sign}${prefix}${Math.round(abs).toLocaleString("tr-TR")}`;
  }

  function fmtPct(v, showPlus = true) {
    const n = num(v);
    if (n === null) return "—";
    const sign = showPlus && n > 0 ? "+" : "";
    return `${sign}${fmtNum(n, 2)}%`;
  }

  function chgClass(v) {
    const n = num(v, 0);
    if (n > 0.0001) return "pos";
    if (n < -0.0001) return "neg";
    return "flat";
  }

  function sigClass(sig) {
    const s = String(sig || "HOLD").toUpperCase();
    if (s === "STRONG_BUY" || s === "BUY" || s === "HOLD" || s === "SELL" || s === "STRONG_SELL" || s === "MEAN_REVERSION") {
      return s;
    }
    return "HOLD";
  }

  function sigLabel(it) {
    if (!it) return "İZLE / TUT";
    if (it.signal_tr) return String(it.signal_tr);
    const map = {
      STRONG_BUY: "GÜÇLÜ AL",
      BUY: "AL",
      HOLD: "İZLE / TUT",
      SELL: "SAT",
      STRONG_SELL: "GÜÇLÜ SAT",
      MEAN_REVERSION: "TEPKİ FIRSATI"
    };
    return map[String(it.signal || "HOLD").toUpperCase()] || "İZLE / TUT";
  }

  function symAvatarColor(sym) {
    let hash = 0;
    const s = String(sym || "BIST");
    for (let i = 0; i < s.length; i++) {
      hash = ((hash << 5) - hash + s.charCodeAt(i)) | 0;
    }
    return AVATAR_COLORS[Math.abs(hash) % AVATAR_COLORS.length];
  }

  function symInitials(sym) {
    const clean = String(sym || "").replace(/\.IS$/i, "").trim();
    return clean.slice(0, 3) || "BST";
  }

  function debounce(fn, ms) {
    let t = 0;
    return (...args) => {
      clearTimeout(t);
      t = setTimeout(() => fn(...args), ms);
    };
  }

  function setVisible(el, show) {
    if (!el) return;
    el.hidden = !show;
    el.classList.toggle("hidden", !show);
    el.style.display = show ? "" : "none";
  }

  function toast(msg, type = "info") {
    const box = $("#toast-container");
    if (!box) return;
    const node = document.createElement("div");
    node.className = `toast toast-${type}`;
    node.textContent = msg;
    box.appendChild(node);
    setTimeout(() => {
      node.style.opacity = "0";
      setTimeout(() => node.remove(), 220);
    }, 3200);
  }

  async function api(url, opts = {}) {
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
      ...opts
    });
    const text = await res.text();
    let data = null;
    try {
      data = text ? JSON.parse(text) : {};
    } catch {
      data = { detail: text };
    }
    if (!res.ok) {
      throw new Error(data?.detail || data?.message || `HTTP ${res.status}`);
    }
    return data;
  }

  /* -------------------- Theme & Shell -------------------- */

  function initTelegram() {
    const tg = window.Telegram?.WebApp;
    if (!tg) return null;
    try {
      tg.ready();
      tg.expand();
      if (tg.setHeaderColor && state.theme === "dark") {
        tg.setHeaderColor("#0b1120");
      }
    } catch {
      /* ignore */
    }
    return tg;
  }

  function applyTheme(theme) {
    state.theme = theme === "light" ? "light" : "dark";
    document.documentElement.dataset.theme = state.theme;
    localStorage.setItem("bistq_theme", state.theme);
    const btn = $("#theme-toggle");
    if (btn) {
      btn.textContent = state.theme === "dark" ? "☀️" : "🌙";
      btn.title = state.theme === "dark" ? "Açık Tema" : "Koyu Tema";
    }
    if (state.view === "analyze" && state.activeCandles.length) {
      requestAnimationFrame(() => drawAnalyzeCharts());
    }
    if (state.view === "tools" && state.btLastEquity) {
      requestAnimationFrame(() => redrawBacktestCharts());
    }
  }

  function applyCurrency(ccy) {
    state.ccy = ccy === "USD" ? "USD" : "TRY";
    localStorage.setItem("bistq_ccy", state.ccy);
    $$(".ccy-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.ccy === state.ccy);
    });
    if (state.marketData) {
      renderMarketPulse(state.marketData);
      renderHighlights();
      renderStockList(true);
    }
    if (state.view === "analyze" && state.activeReport) {
      renderAnalyzeReport(state.activeReport, state.activeRegime, state.activeCandles);
    }
    if (state.view === "portfolio" && state.portfolio) {
      renderPortfolio(state.portfolio);
    }
  }

  function switchView(viewName) {
    const valid = ["market", "analyze", "portfolio", "tools"].includes(viewName) ? viewName : "market";
    state.view = valid;

    $$(".nav-pill, .bnav-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.view === valid);
    });
    ["market", "analyze", "portfolio", "tools"].forEach((v) => {
      const el = $(`#view-${v}`);
      if (!el) return;
      el.classList.toggle("active", v === valid);
      el.hidden = v !== valid;
      el.style.display = v === valid ? "" : "none";
    });

    if (valid === "analyze") {
      if (!state.activeReport || state.activeReport.symbol !== state.activeSymbol) {
        loadAnalysis(state.activeSymbol, state.activeTf);
      } else {
        requestAnimationFrame(() => drawAnalyzeCharts());
      }
    } else if (valid === "portfolio") {
      loadPortfolio();
    } else if (valid === "tools") {
      renderSectors();
      if (!state.settings) loadSettings();
      if (state.btLastEquity) requestAnimationFrame(() => redrawBacktestCharts());
    }
    window.scrollTo({ top: 0, behavior: "instant" });
  }

  /* -------------------- Plain-Turkish Guidance Helpers -------------------- */

  function regimeGuideText(regime) {
    if (!regime) return "Piyasa verisi yükleniyor...";
    const st = String(regime.state || "CAUTION").toUpperCase();
    const minScore = num(regime.min_buy_score);
    const minStr = minScore !== null ? ` (Yeni AL eşiği: ${Math.round(minScore)} puan)` : "";
    if (st === "BULL") {
      return `Piyasa yükseliş eğiliminde. Trend ve hacim destekli AL sinyalleri daha yüksek olasılıkla çalışır.${minStr}`;
    }
    if (st === "BEAR") {
      return `Piyasa düşüş ve yüksek risk bölgesinde. Sadece çok güçlü hisselerde küçük pozisyon ve sıkı stop önerilir.${minStr}`;
    }
    return `Piyasa yatay ve seçici ilerliyor. Yüksek puanlı, riski düşük ve destek üstündeki hisseleri tercih edin.${minStr}`;
  }

  function verdictText(r, regime) {
    const sig = String(r.signal || "HOLD").toUpperCase();
    const score = num(r.composite_score, 0);
    const minBuy = num(regime?.min_buy_score, 68);
    const tp = r.trade_plan || {};
    const mr = r.mean_reversion || {};
    const mtf = r.mtf_confirmation || {};

    if (sig === "STRONG_BUY") {
      return {
        tone: "bull",
        head: `Güçlü Alım Bölgesi (${fmtNum(score, 0)}/100)`,
        body: `Trend, momentum ve teknik göstergeler yükselişi destekliyor. Stop seviyesine sadık kalarak ${tp.tp1_gain_pct ? `%${fmtNum(tp.tp1_gain_pct, 1)} ilk hedef` : "hedef kâr"} takip edilebilir.`
      };
    }
    if (sig === "BUY") {
      return {
        tone: "bull",
        head: `Kademeli Alım Sinyali (${fmtNum(score, 0)}/100)`,
        body: `Teknik görünüm olumlu ve piyasa eşiğinin (${Math.round(minBuy)}) üzerinde. Ani dalgalanmalara karşı belirlenen zarar-kes seviyesini kullanın.`
      };
    }
    if (sig === "SELL" || sig === "STRONG_SELL") {
      return {
        tone: "bear",
        head: `${sig === "STRONG_SELL" ? "Güçlü Satış Baskısı" : "Zayıf Görünüm / Satış"} (${fmtNum(score, 0)}/100)`,
        body: `Satış momentumu baskın görünüyor. Yeni alım için acele etmeyip fiyatın destek üzerinde güçlenmesini beklemek daha güvenli olur.`
      };
    }
    const extra = mr.triggered
      ? " Ortalamaya tepki fırsatı radarda olsa da teyit bekleniyor."
      : score < minBuy
        ? ` Mevcut ${fmtNum(score, 0)} puan, piyasa rejiminin aradığı ${Math.round(minBuy)} AL eşiğinin biraz altında.`
        : mtf.aligned === false
          ? " Kısa ve uzun zaman dilimleri henüz tam uyuşmadı."
          : " Mevcut pozisyon korunabilir; yeni alım için net kırılım izlenmeli.";
    return {
      tone: "caution",
      head: `Bekle ve İzle (${fmtNum(score, 0)}/100)`,
      body: `Hisse nötr/kararsız bölgede seyrediyor.${extra}`
    };
  }

  /* -------------------- Market View -------------------- */

  function readMarketCache() {
    try {
      const raw = localStorage.getItem(CACHE_KEY);
      if (!raw) return null;
      const parsed = JSON.parse(raw);
      if (!parsed || !parsed.data || !Array.isArray(parsed.data.items)) return null;
      return parsed;
    } catch {
      return null;
    }
  }

  function writeMarketCache(data) {
    try {
      localStorage.setItem(CACHE_KEY, JSON.stringify({ ts: Date.now(), data }));
    } catch {
      /* ignore quota errors */
    }
  }

  function hydrateMarketData(data) {
    state.marketData = data;
    state.items = Array.isArray(data?.items) ? data.items : [];
    state.itemMap.clear();
    for (const it of state.items) {
      if (it?.symbol) state.itemMap.set(String(it.symbol).toUpperCase(), it);
    }

    const hdrCount = $("#hdr-count");
    if (hdrCount) hdrCount.textContent = `${state.items.length || data?.total_count || 0} Hisse`;

    populateFilterDropdowns(data);
    renderMarketPulse(data);
    updateQuickCounts();
    applyFiltersAndRender(true);
    if (state.view === "tools") renderSectors();
  }

  async function loadMarketData(forceRefresh = false) {
    if (state.isRefreshing) return;
    state.isRefreshing = true;
    const btnRef = $("#btn-refresh");
    if (btnRef) btnRef.disabled = true;

    try {
      const data = await api(`/api/screener/all?refresh=${forceRefresh ? "true" : "false"}`);
      writeMarketCache(data);
      hydrateMarketData(data);
      if (forceRefresh) toast("Piyasa verileri güncellendi", "success");
    } catch (err) {
      toast(`Veri alınamadı: ${err.message}`, "error");
    } finally {
      state.isRefreshing = false;
      if (btnRef) btnRef.disabled = false;
    }
  }

  function renderMarketPulse(data) {
    const reg = data?.regime || {};
    const xu = num(reg.xu100_close);
    const xuChg = num(reg.xu100_change_pct);
    const fx = num(data?.usdtry_rate);

    const elXu = $("#m-xu");
    if (elXu) elXu.textContent = xu !== null ? fmtNum(xu, 2) : "—";

    const elXuChg = $("#m-xu-chg");
    if (elXuChg) {
      elXuChg.textContent = xuChg !== null ? fmtPct(xuChg) : "—";
      elXuChg.className = `pulse-chg ${chgClass(xuChg)}`;
    }

    const elFx = $("#m-fx");
    if (elFx) elFx.textContent = fx !== null ? `₺${fmtNum(fx, 2)}` : "—";

    const elReg = $("#m-regime");
    if (elReg) {
      const regState = String(reg.state || "CAUTION").toUpperCase();
      elReg.className = `regime-pill ${regState}`;
      elReg.textContent = reg.label_tr || regState;
    }

    const elGuide = $("#m-guide");
    if (elGuide) elGuide.textContent = regimeGuideText(reg);

    const br = data?.full_breadth || {};
    const adv = num(br.advancing, 0);
    const flat = num(br.unchanged, 0);
    const dec = num(br.declining, 0);
    const tot = Math.max(1, num(br.total, adv + flat + dec));

    const bar = $("#m-breadth-bar");
    if (bar) {
      const up = $(".b-up", bar);
      const fl = $(".b-flat", bar);
      const dn = $(".b-down", bar);
      if (up) up.style.width = `${(adv / tot) * 100}%`;
      if (fl) fl.style.width = `${(flat / tot) * 100}%`;
      if (dn) dn.style.width = `${(dec / tot) * 100}%`;
    }

    const brTxt = $("#m-breadth-txt");
    if (brTxt) {
      const ema50 = br.pct_above_ema50 !== undefined ? ` · EMA50 Üstü %${fmtNum(br.pct_above_ema50, 0)}` : "";
      brTxt.textContent = `${adv} Yükselen · ${flat} Yatay · ${dec} Düşen${ema50}`;
    }

    const cnt = data?.counts || {};
    const buyTot = num(cnt.STRONG_BUY, 0) + num(cnt.BUY, 0);
    const mrTot = num(cnt.MEAN_REVERSION, 0);
    const avgRsi = br.avg_rsi !== undefined ? ` · Ort. RSI ${fmtNum(br.avg_rsi, 0)}` : "";
    const sigsEl = $("#m-sigs");
    if (sigsEl) sigsEl.textContent = `${buyTot} AL · ${mrTot} Fırsat${avgRsi}`;
  }

  function populateFilterDropdowns(data) {
    const fMkt = $("#f-market");
    if (fMkt) {
      const prev = state.fMarket;
      const seen = new Map();
      for (const it of state.items) {
        const key = it.submarket || it.submarket_tr;
        if (key && !seen.has(key)) {
          seen.set(key, it.submarket_tr || key);
        }
      }
      const opts = ['<option value="ALL">Tüm Pazarlar</option>'];
      Array.from(seen.entries())
        .sort((a, b) => a[1].localeCompare(b[1], "tr"))
        .forEach(([k, label]) => {
          opts.push(`<option value="${esc(k)}">${esc(label)}</option>`);
        });
      fMkt.innerHTML = opts.join("");
      fMkt.value = seen.has(prev) ? prev : "ALL";
      state.fMarket = fMkt.value;
    }

    const fSec = $("#f-sector");
    if (fSec) {
      const prev = state.fSector;
      const secs = new Set();
      if (Array.isArray(data?.sectors)) {
        data.sectors.forEach((s) => s?.sector && secs.add(s.sector));
      } else {
        state.items.forEach((it) => it?.sector && secs.add(it.sector));
      }
      const opts = ['<option value="ALL">Tüm Sektörler</option>'];
      Array.from(secs)
        .sort((a, b) => a.localeCompare(b, "tr"))
        .forEach((s) => {
          opts.push(`<option value="${esc(s)}">${esc(s)}</option>`);
        });
      fSec.innerHTML = opts.join("");
      fSec.value = secs.has(prev) ? prev : "ALL";
      state.fSector = fSec.value;
    }
  }

  function updateQuickCounts() {
    let buy = 0;
    let mr = 0;
    for (const it of state.items) {
      const s = String(it.signal || "").toUpperCase();
      if (s === "BUY" || s === "STRONG_BUY") buy++;
      if (it.mean_reversion?.triggered) mr++;
    }
    const cAll = $("#qc-all");
    const cBuy = $("#qc-buy");
    const cMr = $("#qc-mr");
    if (cAll) cAll.textContent = String(state.items.length);
    if (cBuy) cBuy.textContent = String(buy);
    if (cMr) cMr.textContent = String(mr);
  }

  function matchesFilters(it) {
    if (state.qf === "BUY") {
      const s = String(it.signal || "").toUpperCase();
      if (s !== "BUY" && s !== "STRONG_BUY") return false;
    } else if (state.qf === "MR") {
      if (!it.mean_reversion?.triggered) return false;
    } else if (state.qf === "BIST30") {
      if (!it.is_bist30) return false;
    } else if (state.qf === "BIST100") {
      if (!it.is_bist100) return false;
    } else if (state.qf === "BYF") {
      const sub = `${it.submarket || ""} ${it.submarket_tr || ""} ${it.sector || ""}`.toLocaleUpperCase("tr-TR");
      if (!sub.includes("BYF") && !sub.includes("ETF") && !sub.includes("FON")) return false;
    } else if (state.qf === "SAFE") {
      const sr = String(it.safety_risk || "").toLocaleUpperCase("tr-TR");
      const fg = String(it.fund_grade || "").toUpperCase();
      if (sr !== "LOW" && sr !== "DÜŞÜK" && fg !== "A" && fg !== "B") return false;
    }

    if (state.fMarket !== "ALL") {
      if (it.submarket !== state.fMarket && it.submarket_tr !== state.fMarket) return false;
    }
    if (state.fSector !== "ALL" && it.sector !== state.fSector) return false;

    if (state.search) {
      const q = state.search.toLocaleUpperCase("tr-TR");
      const hay = `${it.symbol || ""} ${it.name || ""} ${it.sector || ""}`.toLocaleUpperCase("tr-TR");
      if (!hay.includes(q)) return false;
    }
    return true;
  }

  function sortItems(arr) {
    const mode = state.fSort;
    arr.sort((a, b) => {
      if (mode === "chg_desc") return (num(b.change_pct, -999) - num(a.change_pct, -999));
      if (mode === "chg_asc") return (num(a.change_pct, 999) - num(b.change_pct, 999));
      if (mode === "mr_desc") return (num(b.mean_reversion?.score, -1) - num(a.mean_reversion?.score, -1));
      if (mode === "rsi_asc") return (num(a.rsi, 999) - num(b.rsi, 999));
      if (mode === "sym_asc") return String(a.symbol || "").localeCompare(String(b.symbol || ""), "tr");
      return (num(b.composite_score, -1) - num(a.composite_score, -1));
    });
  }

  function applyFiltersAndRender(includeHighlights = true) {
    const out = state.items.filter(matchesFilters);
    sortItems(out);
    state.filtered = out;

    const cntLbl = $("#list-count-lbl");
    if (cntLbl) cntLbl.textContent = `${out.length} enstrüman listeleniyor`;

    const asOfEl = $("#list-asof");
    if (asOfEl) {
      asOfEl.textContent = state.marketData?.as_of ? `Güncelleme: ${state.marketData.as_of}` : "";
    }

    if (includeHighlights) renderHighlights();
    renderStockList(true);
  }

  function renderHighlights() {
    const wrap = $("#highlights-wrap");
    const strip = $("#hl-strip");
    if (!wrap || !strip) return;

    const cleanState =
      !state.search && state.qf === "ALL" && state.fMarket === "ALL" && state.fSector === "ALL";
    if (!cleanState || state.items.length === 0) {
      setVisible(wrap, false);
      return;
    }

    const buys = state.items.filter((x) => {
      const s = String(x.signal || "").toUpperCase();
      return s === "STRONG_BUY" || s === "BUY" || x.mean_reversion?.triggered;
    });
    buys.sort((a, b) => num(b.composite_score, 0) - num(a.composite_score, 0));
    const picks = buys.slice(0, 8);

    if (!picks.length) {
      setVisible(wrap, false);
      return;
    }

    setVisible(wrap, true);
    strip.innerHTML = picks
      .map((it) => {
        const sc = sigClass(it.signal);
        const cc = chgClass(it.change_pct);
        return `
          <button type="button" class="hl-card" data-sym="${esc(it.symbol)}">
            <div class="hl-top">
              <span class="hl-sym">${esc(it.symbol)}</span>
              <span class="sig-pill ${sc}">${esc(sigLabel(it))}</span>
            </div>
            <div class="hl-name">${esc(it.name || it.sector || "")}</div>
            <div class="hl-bot">
              <span class="hl-px">${esc(fmtPx(it.price, it.price_usd))}</span>
              <span class="hl-chg ${cc}">${esc(fmtPct(it.change_pct))}</span>
              <span class="hl-score">${fmtInt(it.composite_score)}p</span>
            </div>
          </button>`;
      })
      .join("");
  }

  function buildMobileRow(it) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "m-row";
    btn.dataset.sym = it.symbol;

    const sc = sigClass(it.signal);
    const cc = chgClass(it.change_pct);
    const bg = symAvatarColor(it.symbol);
    const tags = [
      it.is_bist30 ? "B30" : it.is_bist100 ? "B100" : "",
      it.mean_reversion?.triggered ? "Fırsat" : "",
      it.sector || ""
    ].filter(Boolean).slice(0, 2).join(" · ");

    btn.innerHTML = `
      <div class="sym-avatar" style="background:${bg}">${esc(symInitials(it.symbol))}</div>
      <div class="m-main">
        <div class="m-top">
          <span class="m-sym">${esc(it.symbol)}</span>
          <span class="sig-pill ${sc}">${esc(sigLabel(it))}</span>
        </div>
        <div class="m-sub">${esc(it.name || "")}${tags ? ` · ${esc(tags)}` : ""}</div>
      </div>
      <div class="m-right">
        <div class="m-px">${esc(fmtPx(it.price, it.price_usd))}</div>
        <div class="m-meta">
          <span class="${cc}">${esc(fmtPct(it.change_pct))}</span>
          <span class="m-sc">${fmtInt(it.composite_score)}p</span>
        </div>
      </div>`;
    return btn;
  }

  function buildDesktopRow(it) {
    const tr = document.createElement("tr");
    tr.dataset.sym = it.symbol;
    const sc = sigClass(it.signal);
    const cc = chgClass(it.change_pct);
    const bg = symAvatarColor(it.symbol);
    const tp = it.trade_plan || {};
    const tpStr = tp.tp1_gain_pct ? `+${fmtNum(tp.tp1_gain_pct, 1)}%` : "—";
    const rsiStr = it.rsi !== undefined && it.rsi !== null ? fmtNum(it.rsi, 0) : "—";

    tr.innerHTML = `
      <td>
        <div class="tbl-sym-cell">
          <span class="sym-avatar" style="background:${bg}">${esc(symInitials(it.symbol))}</span>
          <div>
            <div class="tbl-sym">${esc(it.symbol)}${it.is_bist30 ? ' <span class="tag-mini">B30</span>' : ""}</div>
            <div class="tbl-name">${esc(it.name || "")}</div>
          </div>
        </div>
      </td>
      <td class="num">${esc(fmtPx(it.price, it.price_usd))}</td>
      <td class="num ${cc}">${esc(fmtPct(it.change_pct))}</td>
      <td><span class="sig-pill ${sc}">${esc(sigLabel(it))}</span></td>
      <td class="num"><strong>${fmtInt(it.composite_score)}</strong></td>
      <td class="num">${esc(rsiStr)}</td>
      <td class="num">${esc(tpStr)}</td>
      <td>${esc(it.sector || it.submarket_tr || "—")}</td>`;
    return tr;
  }

  function renderStockList(reset = false) {
    const box = $("#stock-list-container");
    const moreBar = $("#load-more-bar");
    const moreBtn = $("#btn-load-more");
    if (!box) return;

    if (reset) {
      state.renderedCount = 0;
      box.innerHTML = "";
    }

    if (state.filtered.length === 0) {
      box.innerHTML = `
        <div class="empty-card">
          <div>Eşleşen hisse bulunamadı.</div>
          <button type="button" class="btn-secondary" id="btn-empty-clear">Filtreleri Sıfırla</button>
        </div>`;
      const bClear = $("#btn-empty-clear", box);
      if (bClear) bClear.addEventListener("click", clearAllFilters);
      setVisible(moreBar, false);
      return;
    }

    const slice = state.filtered.slice(state.renderedCount, state.renderedCount + BATCH_SIZE);
    if (slice.length > 0) {
      if (state.isDesktop) {
        let tbody = $("table.desktop-tbl tbody", box);
        if (!tbody) {
          box.innerHTML = `
            <table class="desktop-tbl">
              <thead>
                <tr>
                  <th>Hisse</th>
                  <th class="num">Fiyat</th>
                  <th class="num">Değişim</th>
                  <th>Sinyal</th>
                  <th class="num">Puan</th>
                  <th class="num">RSI</th>
                  <th class="num">TP1</th>
                  <th>Sektör</th>
                </tr>
              </thead>
              <tbody></tbody>
            </table>`;
          tbody = $("table.desktop-tbl tbody", box);
        }
        const frag = document.createDocumentFragment();
        for (const it of slice) frag.appendChild(buildDesktopRow(it));
        tbody.appendChild(frag);
      } else {
        const frag = document.createDocumentFragment();
        for (const it of slice) frag.appendChild(buildMobileRow(it));
        box.appendChild(frag);
      }
      state.renderedCount += slice.length;
    }

    const remaining = state.filtered.length - state.renderedCount;
    if (remaining > 0) {
      setVisible(moreBar, true);
      if (moreBtn) {
        moreBtn.textContent = `Daha Fazla Göster (+${Math.min(BATCH_SIZE, remaining)} / Kalan ${remaining})`;
      }
    } else {
      setVisible(moreBar, false);
    }
  }

  function clearAllFilters() {
    state.qf = "ALL";
    state.fMarket = "ALL";
    state.fSector = "ALL";
    state.fSort = "score_desc";
    state.search = "";

    const qs = $("#q-search");
    if (qs) qs.value = "";
    setVisible($("#q-clear"), false);
    setVisible($("#q-suggest"), false);

    if ($("#f-market")) $("#f-market").value = "ALL";
    if ($("#f-sector")) $("#f-sector").value = "ALL";
    if ($("#f-sort")) $("#f-sort").value = "score_desc";

    $$("[data-qf]").forEach((b) => b.classList.toggle("active", b.dataset.qf === "ALL"));
    applyFiltersAndRender(true);
  }

  function renderSearchSuggest(query) {
    const box = $("#q-suggest");
    if (!box) return;
    const q = String(query || "").trim().toLocaleUpperCase("tr-TR");
    if (!q || !state.items.length) {
      setVisible(box, false);
      return;
    }

    const starts = [];
    const symMatch = [];
    const nameMatch = [];
    for (const it of state.items) {
      const sym = String(it.symbol || "").toLocaleUpperCase("tr-TR");
      const name = String(it.name || "").toLocaleUpperCase("tr-TR");
      if (sym.startsWith(q)) starts.push(it);
      else if (sym.includes(q)) symMatch.push(it);
      else if (name.includes(q)) nameMatch.push(it);
      if (starts.length >= 7) break;
    }
    const matches = [...starts, ...symMatch, ...nameMatch].slice(0, 7);
    if (!matches.length) {
      setVisible(box, false);
      return;
    }

    box.innerHTML = matches
      .map((it) => {
        const sc = sigClass(it.signal);
        return `
          <button type="button" class="suggest-item" data-sym="${esc(it.symbol)}">
            <div class="sug-left">
              <strong>${esc(it.symbol)}</strong>
              <span>${esc(it.name || it.sector || "")}</span>
            </div>
            <div class="sug-right">
              <span class="sig-pill ${sc}">${esc(sigLabel(it))}</span>
              <span>${esc(fmtPx(it.price, it.price_usd))}</span>
            </div>
          </button>`;
      })
      .join("");
    setVisible(box, true);
  }

  /* -------------------- Analyze View -------------------- */

  function openAnalyze(sym, tf = state.activeTf) {
    const clean = String(sym || "THYAO").trim().toUpperCase().replace(/\.IS$/i, "");
    if (!clean) return;
    state.activeSymbol = clean;
    state.activeTf = tf || "1d";

    const inp = $("#an-sym-input");
    if (inp) inp.value = clean;

    $$(".an-tf").forEach((b) => b.classList.toggle("active", b.dataset.tf === state.activeTf));
    setVisible($("#q-suggest"), false);

    if (state.view !== "analyze") {
      switchView("analyze");
    } else {
      loadAnalysis(clean, state.activeTf);
    }
  }

  async function loadAnalysis(sym, tf = "1d") {
    const clean = String(sym || "THYAO").trim().toUpperCase().replace(/\.IS$/i, "");
    state.activeSymbol = clean;
    state.activeTf = tf;

    const inp = $("#an-sym-input");
    if (inp) inp.value = clean;
    $$(".an-tf").forEach((b) => b.classList.toggle("active", b.dataset.tf === tf));

    const key = `${clean}|${tf}`;
    const cached = state.analyzeCache.get(key);
    if (cached && Date.now() - cached.ts < ANALYZE_TTL_MS) {
      renderAnalyzeReport(cached.data.report, cached.data.regime, cached.data.candles);
      return;
    }

    const previewItem = state.itemMap.get(clean);
    if (previewItem) {
      if ($("#an-title")) $("#an-title").textContent = `${clean} — ${previewItem.name || ""}`;
      if ($("#an-px")) $("#an-px").textContent = fmtPx(previewItem.price, previewItem.price_usd);
    } else if ($("#an-title")) {
      $("#an-title").textContent = `${clean} Yükleniyor...`;
    }
    const vBox = $("#an-verdict");
    if (vBox) vBox.innerHTML = `<div class="verdict-head">Detaylı teknik & temel analiz hesaplanıyor...</div>`;

    try {
      const data = await api(`/api/analyze/${encodeURIComponent(clean)}?timeframe=${encodeURIComponent(tf)}`);
      if (!data?.report) throw new Error("Analiz raporu boş döndü");
      state.analyzeCache.set(key, { ts: Date.now(), data });
      if (state.activeSymbol === clean && state.activeTf === tf) {
        renderAnalyzeReport(data.report, data.regime || state.marketData?.regime, data.candles || []);
      }
    } catch (err) {
      if (vBox) vBox.innerHTML = `<div class="verdict-head">Analiz alınamadı</div><div class="verdict-body">${esc(err.message)}</div>`;
      toast(`Analiz hatası: ${err.message}`, "error");
    }
  }

  function computePositionSizing(report, regime) {
    const tp = report?.trade_plan || {};
    const entry = num(tp.entry_price, num(report?.price, 0));
    const stop = num(tp.stop_loss, entry > 0 ? entry * 0.96 : 0);
    const cap = num(state.selectedCap, 100000);
    const riskPct = num(state.settings?.risk_per_trade_pct, 1.0) / 100;
    const maxPosPct = num(state.settings?.max_position_pct, 20) / 100;
    const mult = num(regime?.risk_multiplier, 1.0);

    const riskPerShare = entry > stop && stop > 0 ? (entry - stop) : Math.max(0.01, entry * 0.03);
    const riskBudget = cap * riskPct * mult;
    let shares = 0;
    if (entry > 0) {
      const byRisk = Math.floor(riskBudget / riskPerShare);
      const byMaxCap = Math.floor((cap * maxPosPct) / entry);
      shares = Math.max(0, Math.min(byRisk, byMaxCap));
    }
    const posVal = shares * entry;
    const totalRisk = shares * riskPerShare;
    return {
      entry,
      stop,
      tp1: num(tp.take_profit_1, entry > 0 ? entry * 1.06 : 0),
      tp2: num(tp.take_profit_2, entry > 0 ? entry * 1.12 : 0),
      stopPct: num(tp.stop_distance_pct, entry > 0 ? ((entry - stop) / entry) * 100 : 0),
      tp1Pct: num(tp.tp1_gain_pct, entry > 0 && tp.take_profit_1 ? ((tp.take_profit_1 - entry) / entry) * 100 : 0),
      tp2Pct: num(tp.tp2_gain_pct, entry > 0 && tp.take_profit_2 ? ((tp.take_profit_2 - entry) / entry) * 100 : 0),
      shares,
      posVal,
      totalRisk,
      cap
    };
  }

  function renderPlanAndSizing(report, regime) {
    const sz = computePositionSizing(report, regime);
    const lotMeta = $("#an-lot-meta");
    if (lotMeta) {
      lotMeta.textContent = `${fmtMoney(sz.cap)} sermaye için öneri: ${fmtInt(sz.shares)} Lot (${fmtMoney(sz.posVal)} · Maks Risk: ${fmtMoney(sz.totalRisk)})`;
    }

    $$("#cap-pills .cap-pill").forEach((b) => {
      b.classList.toggle("active", Number(b.dataset.cap) === state.selectedCap);
    });

    const grid = $("#an-plan-grid");
    if (grid) {
      const usdRate = num(state.marketData?.usdtry_rate, 0);
      const pxStr = (v) => (v > 0 ? fmtPx(v, usdRate > 0 ? v / usdRate : null) : "—");
      grid.innerHTML = `
        <div class="plan-box">
          <div class="plan-lbl">Giriş Bölgesi</div>
          <div class="plan-val">${esc(pxStr(sz.entry))}</div>
          <div class="plan-sub">${fmtInt(sz.shares)} Lot önerisi</div>
        </div>
        <div class="plan-box plan-stop">
          <div class="plan-lbl">Zarar Kes (Stop)</div>
          <div class="plan-val neg">${esc(pxStr(sz.stop))}</div>
          <div class="plan-sub">-${fmtNum(Math.abs(sz.stopPct), 2)}% mesafe</div>
        </div>
        <div class="plan-box plan-tp">
          <div class="plan-lbl">1. Hedef (TP1)</div>
          <div class="plan-val pos">${esc(pxStr(sz.tp1))}</div>
          <div class="plan-sub">+${fmtNum(sz.tp1Pct, 2)}% getiri</div>
        </div>
        <div class="plan-box plan-tp">
          <div class="plan-lbl">2. Hedef (TP2)</div>
          <div class="plan-val pos">${esc(pxStr(sz.tp2))}</div>
          <div class="plan-sub">+${fmtNum(sz.tp2Pct, 2)}% getiri</div>
        </div>`;
    }
    return sz;
  }

  function renderAnalyzeReport(r, regime, candles) {
    state.activeReport = r;
    state.activeRegime = regime;
    state.activeCandles = candles || [];

    if ($("#an-title")) {
      $("#an-title").textContent = r.name ? `${r.symbol} — ${r.name}` : r.symbol;
    }
    const sigEl = $("#an-sig");
    if (sigEl) {
      sigEl.className = `sig-pill ${sigClass(r.signal)}`;
      sigEl.textContent = sigLabel(r);
    }

    const subEl = $("#an-sub");
    if (subEl) {
      const parts = [
        r.sector,
        r.submarket_tr || r.submarket,
        r.confidence !== undefined ? `Güven %${fmtNum(r.confidence, 0)}` : "",
        r.rsi !== undefined ? `RSI ${fmtNum(r.rsi, 1)}` : ""
      ].filter(Boolean);
      subEl.textContent = parts.join(" · ");
    }

    if ($("#an-px")) $("#an-px").textContent = fmtPx(r.price, r.price_usd);
    const chgEl = $("#an-chg");
    if (chgEl) {
      chgEl.textContent = fmtPct(r.change_pct);
      chgEl.className = `an-chg ${chgClass(r.change_pct)}`;
    }

    const verdict = verdictText(r, regime);
    const vBox = $("#an-verdict");
    if (vBox) {
      vBox.className = `verdict-box verdict-${verdict.tone}`;
      vBox.innerHTML = `
        <div class="verdict-head">${esc(verdict.head)}</div>
        <div class="verdict-body">${esc(verdict.body)}</div>`;
    }

    renderPlanAndSizing(r, regime);

    const srBox = $("#an-sr-strip");
    if (srBox) {
      const sr = r.support_resistance || {};
      const sup = Array.isArray(sr.supports) ? sr.supports.slice(0, 2) : (sr.nearest_support ? [sr.nearest_support] : []);
      const res = Array.isArray(sr.resistances) ? sr.resistances.slice(0, 2) : (sr.nearest_resistance ? [sr.nearest_resistance] : []);
      const supTxt = sup.length ? sup.map((x) => fmtPx(num(x?.price ?? x))).join(" / ") : "—";
      const resTxt = res.length ? res.map((x) => fmtPx(num(x?.price ?? x))).join(" / ") : "—";
      srBox.innerHTML = `
        <span><strong>Destekler:</strong> ${esc(supTxt)}</span>
        <span><strong>Dirençler:</strong> ${esc(resTxt)}</span>`;
    }

    if ($("#an-score-big")) $("#an-score-big").textContent = `${fmtInt(r.composite_score)}/100`;

    const pilBox = $("#an-pillars");
    if (pilBox) {
      const pil = r.pillars || {};
      const labels = {
        trend: "Trend Gücü",
        momentum: "Momentum",
        volume: "Hacim Akışı",
        volatility: "Oynaklık",
        fundamentals: "Temel Güç",
        relative_strength: "Endeks Göreli",
        ml: "Yapay Zekâ",
        mean_reversion: "Tepki Potansiyeli"
      };
      const entries = Object.entries(pil).filter(([, v]) => num(v) !== null);
      pilBox.innerHTML = entries.length
        ? entries
            .map(([k, v]) => {
              const val = Math.max(0, Math.min(100, num(v, 0)));
              return `
                <div class="pillar-row">
                  <span class="pil-lbl">${esc(labels[k] || k)}</span>
                  <div class="pil-track"><div class="pil-fill" style="width:${val}%"></div></div>
                  <span class="pil-num">${fmtInt(val)}</span>
                </div>`;
            })
            .join("")
        : `<div class="muted">Puan alt kırılımı bulunmuyor.</div>`;
    }

    const rsnEl = $("#an-reasons");
    if (rsnEl) {
      const list = Array.isArray(r.reasons) ? r.reasons : [];
      rsnEl.innerHTML = list.length
        ? list.map((x) => `<li>✅ ${esc(x)}</li>`).join("")
        : `<li class="muted">Öne çıkan ek gerekçe yok.</li>`;
    }

    const wrnEl = $("#an-warnings");
    if (wrnEl) {
      const list = Array.isArray(r.warnings) ? r.warnings : [];
      wrnEl.innerHTML = list.length
        ? list.map((x) => `<li>⚠️ ${esc(x)}</li>`).join("")
        : `<li class="muted">Kritik uyarı bulunmuyor.</li>`;
    }

    renderIntelCards(r);
    renderKapList(r);

    requestAnimationFrame(() => drawAnalyzeCharts());
  }

  function renderIntelCards(r) {
    const grid = $("#an-intel-grid");
    if (!grid) return;

    const fund = r.fundamentals || {};
    const usd = r.usd_analysis || {};
    const safe = r.safety_guard || {};
    const ml = r.ml_meta || {};
    const mtf = r.mtf_confirmation || {};

    const pe = fund.pe ?? fund.fk ?? fund.trailing_pe;
    const pb = fund.pb ?? fund.pddd ?? fund.price_to_book;
    const roe = fund.roe;
    const fundGrade = r.fund_grade || fund.grade || "—";

    const usdPx = usd.usd_price ?? r.price_usd;
    const usdChg = usd.usd_change_pct ?? usd.return_20d_pct;
    const xuRel = usd.xu100_rel_pct ?? usd.relative_xu100_pct;

    const riskLvl = r.safety_risk || safe.risk_level || "Düşük";
    const safeNote = safe.reason || safe.note || (Array.isArray(safe.flags) && safe.flags.join(", ")) || "Likidite ve oynaklık normal sınırda.";

    const mlProb = ml.prob_up ?? ml.probability ?? ml.score;
    const mtfTxt = mtf.summary || mtf.status || (mtf.aligned === true ? "Zaman dilimleri uyumlu" : mtf.aligned === false ? "Zaman dilimleri karışık" : "Standart");

    grid.innerHTML = `
      <div class="intel-card">
        <div class="intel-title">Temel Analiz (Not: ${esc(fundGrade)})</div>
        <div class="intel-row"><span>F/K: <strong>${pe !== undefined ? fmtNum(pe, 1) : "—"}</strong></span><span>PD/DD: <strong>${pb !== undefined ? fmtNum(pb, 2) : "—"}</strong></span></div>
        <div class="intel-sub">${roe !== undefined ? `Özsermaye Kârlılığı: %${fmtNum(roe, 1)}` : esc(fund.summary || "Bilanço rasyoları dengeli.")}</div>
      </div>
      <div class="intel-card">
        <div class="intel-title">Dolar & Endeks Kıyas</div>
        <div class="intel-row"><span>USD Fiyat: <strong>${usdPx ? `$${fmtNum(usdPx, 2)}` : "—"}</strong></span><span>${usdChg !== undefined ? `USD Trend: ${fmtPct(usdChg)}` : ""}</span></div>
        <div class="intel-sub">${xuRel !== undefined ? `XU100 Göreli Güç: ${fmtPct(xuRel)}` : esc(usd.comment || "Döviz bazlı değerleme normal.")}</div>
      </div>
      <div class="intel-card">
        <div class="intel-title">Güvenlik Kalkanı (${esc(riskLvl)})</div>
        <div class="intel-sub">${esc(safeNote)}</div>
      </div>
      <div class="intel-card">
        <div class="intel-title">Yapay Zekâ & Çoklu Zaman</div>
        <div class="intel-row"><span>ML Olasılık: <strong>${mlProb !== undefined ? `%${fmtNum(num(mlProb) <= 1 ? mlProb * 100 : mlProb, 0)}` : "—"}</strong></span></div>
        <div class="intel-sub">${esc(mtfTxt)}</div>
      </div>`;
  }

  function renderKapList(r) {
    const box = $("#an-kap");
    if (!box) return;
    const items = Array.isArray(r.kap_catalysts) ? r.kap_catalysts : [];
    if (!items.length) {
      box.innerHTML = `<div class="muted">Yakın tarihli öne çıkan KAP bildirimi bulunamadı.</div>`;
      return;
    }
    box.innerHTML = items
      .slice(0, 6)
      .map((k) => {
        const title = typeof k === "string" ? k : (k.title || k.headline || k.summary || "KAP Bildirimi");
        const dt = typeof k === "object" && (k.date || k.published_at) ? `<span>${esc(k.date || k.published_at)}</span>` : "";
        return `<div class="kap-item"><strong>${esc(title)}</strong>${dt}</div>`;
      })
      .join("");
  }

  /* -------------------- Canvas Charts & rAF Touch Scrubbing -------------------- */

  function prepCanvas(canvas, cssHeight) {
    if (!canvas) return null;
    const parentW = canvas.parentElement?.clientWidth || canvas.clientWidth || 320;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.max(100, Math.floor(parentW * dpr));
    canvas.height = Math.floor(cssHeight * dpr);
    canvas.style.width = "100%";
    canvas.style.height = `${cssHeight}px`;
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w: parentW, h: cssHeight };
  }

  function drawAnalyzeCharts() {
    const candles = state.activeCandles;
    const pCanvas = $("#price-chart");
    const rCanvas = $("#rsi-chart");
    if (!pCanvas || !candles || !candles.length) return;

    const data = candles.slice(-90);
    const geom = prepCanvas(pCanvas, 240);
    if (!geom) return;
    const { ctx, w, h } = geom;

    const isDark = state.theme === "dark";
    const gridCol = isDark ? "rgba(148,163,184,0.12)" : "rgba(15,23,42,0.08)";
    const txtCol = isDark ? "#94a3b8" : "#64748b";
    const upCol = "#10b981";
    const dnCol = "#ef4444";

    const pad = { l: 8, r: 54, t: 12, b: 18 };
    const pw = Math.max(40, w - pad.l - pad.r);
    const ph = Math.max(40, h - pad.t - pad.b);

    let lo = Infinity;
    let hi = -Infinity;
    for (const c of data) {
      const l = num(c.low, num(c.close));
      const hh = num(c.high, num(c.close));
      if (l !== null && l < lo) lo = l;
      if (hh !== null && hh > hi) hi = hh;
    }
    const tp = state.activeReport?.trade_plan || {};
    [tp.stop_loss, tp.take_profit_1].forEach((lvl) => {
      const v = num(lvl);
      if (v && v > 0 && lo !== Infinity && v > lo * 0.7 && v < hi * 1.35) {
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
    });
    if (!Number.isFinite(lo) || !Number.isFinite(hi) || hi <= lo) {
      lo = 0;
      hi = 100;
    }
    const margin = (hi - lo) * 0.08;
    lo -= margin;
    hi += margin;
    const yOf = (val) => pad.t + ((hi - val) / (hi - lo)) * ph;
    const step = pw / Math.max(1, data.length);
    const xOf = (i) => pad.l + i * step + step * 0.5;

    ctx.clearRect(0, 0, w, h);

    // Horizontal grid
    ctx.strokeStyle = gridCol;
    ctx.lineWidth = 1;
    ctx.font = "11px system-ui, sans-serif";
    ctx.fillStyle = txtCol;
    for (let i = 0; i <= 4; i++) {
      const val = lo + ((hi - lo) * i) / 4;
      const y = yOf(val);
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(w - pad.r, y);
      ctx.stroke();
      ctx.fillText(fmtNum(val, val >= 1000 ? 0 : 2), w - pad.r + 4, y + 4);
    }

    // Trade plan guide lines
    const drawGuide = (val, color, label) => {
      const v = num(val);
      if (!v || v < lo || v > hi) return;
      const y = yOf(v);
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = color;
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(w - pad.r, y);
      ctx.stroke();
      ctx.fillStyle = color;
      ctx.fillText(label, pad.l + 4, y - 3);
      ctx.restore();
    };
    drawGuide(tp.stop_loss, "#ef4444", "Stop");
    drawGuide(tp.take_profit_1, "#10b981", "TP1");

    // EMA lines helper
    const drawLine = (field, color) => {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.3;
      ctx.beginPath();
      let started = false;
      data.forEach((c, i) => {
        const v = num(c[field]);
        if (v === null || v <= 0) return;
        const x = xOf(i);
        const y = yOf(v);
        if (!started) {
          ctx.moveTo(x, y);
          started = true;
        } else {
          ctx.lineTo(x, y);
        }
      });
      if (started) ctx.stroke();
      ctx.restore();
    };

    drawLine("ema50", "#f59e0b");
    drawLine("ema21", "#38bdf8");

    // Candlesticks
    const bodyW = Math.max(2, Math.min(8, step * 0.62));
    for (let i = 0; i < data.length; i++) {
      const c = data[i];
      const o = num(c.open, num(c.close));
      const cl = num(c.close);
      const hVal = num(c.high, Math.max(o, cl));
      const lVal = num(c.low, Math.min(o, cl));
      if (cl === null) continue;
      const x = xOf(i);
      const bull = cl >= o;
      ctx.strokeStyle = bull ? upCol : dnCol;
      ctx.fillStyle = bull ? upCol : dnCol;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x, yOf(hVal));
      ctx.lineTo(x, yOf(lVal));
      ctx.stroke();

      const yTop = yOf(Math.max(o, cl));
      const yBot = yOf(Math.min(o, cl));
      ctx.fillRect(x - bodyW / 2, yTop, bodyW, Math.max(1.5, yBot - yTop));
    }

    // Active scrub crosshair
    if (state.scrubIdx >= 0 && state.scrubIdx < data.length) {
      const x = xOf(state.scrubIdx);
      const cl = num(data[state.scrubIdx].close);
      ctx.save();
      ctx.setLineDash([3, 3]);
      ctx.strokeStyle = isDark ? "rgba(255,255,255,0.45)" : "rgba(15,23,42,0.45)";
      ctx.beginPath();
      ctx.moveTo(x, pad.t);
      ctx.lineTo(x, h - pad.b);
      ctx.stroke();
      if (cl !== null) {
        const y = yOf(cl);
        ctx.setLineDash([]);
        ctx.fillStyle = "#38bdf8";
        ctx.beginPath();
        ctx.arc(x, y, 4, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    }

    state.chartGeom = { data, pad, step, w };

    // RSI subchart
    if (rCanvas) {
      const rGeom = prepCanvas(rCanvas, 74);
      if (rGeom) {
        const { ctx: rCtx, w: rw, h: rh } = rGeom;
        rCtx.clearRect(0, 0, rw, rh);
        const rPad = { l: 8, r: 54, t: 8, b: 8 };
        const rph = rh - rPad.t - rPad.b;
        const ry = (v) => rPad.t + ((100 - v) / 100) * rph;

        rCtx.strokeStyle = gridCol;
        rCtx.setLineDash([3, 3]);
        [30, 70].forEach((lvl) => {
          rCtx.beginPath();
          rCtx.moveTo(rPad.l, ry(lvl));
          rCtx.lineTo(rw - rPad.r, ry(lvl));
          rCtx.stroke();
        });
        rCtx.setLineDash([]);

        rCtx.strokeStyle = "#a78bfa";
        rCtx.lineWidth = 1.5;
        rCtx.beginPath();
        let started = false;
        data.forEach((c, i) => {
          const v = num(c.rsi);
          if (v === null) return;
          const x = rPad.l + i * step + step * 0.5;
          const y = ry(Math.max(0, Math.min(100, v)));
          if (!started) {
            rCtx.moveTo(x, y);
            started = true;
          } else {
            rCtx.lineTo(x, y);
          }
        });
        if (started) rCtx.stroke();
      }
    }
  }

  function updateChartScrub(clientX) {
    const geom = state.chartGeom;
    const canvas = $("#price-chart");
    const tip = $("#chart-tip");
    if (!geom || !canvas) return;

    const rect = canvas.getBoundingClientRect();
    const x = clientX - rect.left;
    const idx = Math.max(0, Math.min(geom.data.length - 1, Math.floor((x - geom.pad.l) / geom.step)));
    if (idx === state.scrubIdx) return;
    state.scrubIdx = idx;

    const c = geom.data[idx];
    if (tip && c) {
      const dt = c.date ? String(c.date).slice(0, 10) : "";
      const rsiStr = c.rsi !== undefined && c.rsi !== null ? ` · RSI ${fmtNum(c.rsi, 0)}` : "";
      tip.textContent = `${dt} · Aç ${fmtNum(c.open)} · Yük ${fmtNum(c.high)} · Düş ${fmtNum(c.low)} · Kap ${fmtNum(c.close)}${rsiStr}`;
    }

    if (!state.scrubRaf) {
      state.scrubRaf = requestAnimationFrame(() => {
        state.scrubRaf = 0;
        drawAnalyzeCharts();
      });
    }
  }

  /* -------------------- Portfolio View -------------------- */

  async function loadPortfolio() {
    try {
      const data = await api("/api/portfolio");
      state.portfolio = data;
      renderPortfolio(data);
    } catch (err) {
      toast(`Portföy alınamadı: ${err.message}`, "error");
    }
  }

  function renderPortfolio(raw) {
    const pf = raw?.portfolio || raw || {};
    const cash = num(pf.cash ?? pf.cash_balance ?? pf.available_cash, 0);
    const equity = num(pf.equity ?? pf.total_equity, cash);
    const pnl = num(pf.total_pnl ?? pf.pnl, equity - num(pf.initial_capital, equity));
    const pnlPct = num(pf.total_pnl_pct ?? pf.pnl_pct, 0);
    const maxPos = num(pf.max_positions ?? state.settings?.max_open_positions, 5);
    const positions = pf.positions || pf.open_positions || [];
    const history = pf.history || pf.trade_history || pf.closed_trades || [];

    if ($("#pf-limit")) $("#pf-limit").textContent = `${positions.length}/${maxPos} Pozisyon`;
    if ($("#pf-equity")) $("#pf-equity").textContent = fmtMoney(equity);
    const pnlEl = $("#pf-pnl");
    if (pnlEl) {
      pnlEl.textContent = `${fmtMoney(pnl)} (${fmtPct(pnlPct)})`;
      pnlEl.className = `pf-pnl ${chgClass(pnl)}`;
    }

    const sub = $("#pf-sub-grid");
    if (sub) {
      const invested = Math.max(0, equity - cash);
      const wins = history.filter((t) => num(t.pnl ?? t.realized_pnl, 0) > 0).length;
      const wr = history.length ? `${Math.round((wins / history.length) * 100)}%` : "—";
      sub.innerHTML = `
        <div class="pf-kpi"><span>Nakit</span><strong>${esc(fmtMoney(cash))}</strong></div>
        <div class="pf-kpi"><span>Hissede</span><strong>${esc(fmtMoney(invested))}</strong></div>
        <div class="pf-kpi"><span>Kapanan İşlem</span><strong>${history.length}</strong></div>
        <div class="pf-kpi"><span>Başarı Oranı</span><strong>${wr}</strong></div>`;
    }

    const posEl = $("#pf-pos-list");
    if (posEl) {
      posEl.innerHTML = positions.length
        ? positions
            .map((p) => {
              const sym = p.symbol || p.ticker;
              const sh = num(p.shares ?? p.quantity, 0);
              const avg = num(p.avg_price ?? p.entry_price, 0);
              const cur = num(p.current_price ?? p.price, avg);
              const uPnl = num(p.unrealized_pnl ?? p.pnl, (cur - avg) * sh);
              const uPct = num(p.unrealized_pnl_pct ?? p.pnl_pct, avg > 0 ? ((cur - avg) / avg) * 100 : 0);
              return `
                <div class="pf-card">
                  <div class="pf-card-top">
                    <button type="button" class="link-sym" data-open-sym="${esc(sym)}">${esc(sym)}</button>
                    <span class="${chgClass(uPnl)}"><strong>${esc(fmtMoney(uPnl))} (${esc(fmtPct(uPct))})</strong></span>
                  </div>
                  <div class="pf-card-sub">${fmtInt(sh)} Lot · Maliyet ${esc(fmtPx(avg))} · Güncel ${esc(fmtPx(cur))}</div>
                  <div class="pf-card-actions">
                    <button type="button" class="btn-mini btn-sell" data-sell-sym="${esc(sym)}" data-sell-sh="${sh}">Tamamını Sat</button>
                  </div>
                </div>`;
            })
            .join("")
        : `<div class="muted">Açık sanal pozisyon bulunmuyor. Analiz ekranından alım ekleyebilirsiniz.</div>`;
    }

    const histEl = $("#pf-hist-list");
    if (histEl) {
      histEl.innerHTML = history.length
        ? history
            .slice(-15)
            .reverse()
            .map((h) => {
              const p = num(h.pnl ?? h.realized_pnl, 0);
              const sym = h.symbol || h.ticker || "";
              const rsn = h.exit_reason || h.reason || h.action || "Kapanış";
              const dt = h.exit_date || h.date || "";
              return `
                <div class="hist-row">
                  <div><strong>${esc(sym)}</strong> <span class="muted">${esc(rsn)} ${dt ? `· ${esc(String(dt).slice(0, 10))}` : ""}</span></div>
                  <strong class="${chgClass(p)}">${esc(fmtMoney(p))}</strong>
                </div>`;
            })
            .join("")
        : `<div class="muted">Henüz kapanmış işlem geçmişi yok.</div>`;
    }
  }

  /* -------------------- Tools View (Sectors, Backtest, Corr, Settings) -------------------- */

  function switchTool(tool) {
    state.activeTool = tool;
    $$(".tool-tab").forEach((b) => b.classList.toggle("active", b.dataset.tool === tool));
    ["sectors", "backtest", "corr", "settings"].forEach((t) => {
      const el = $(`#tool-${t}`);
      if (!el) return;
      el.classList.toggle("active", t === tool);
      el.hidden = t !== tool;
      el.style.display = t === tool ? "" : "none";
    });
    if (tool === "sectors") renderSectors();
    if (tool === "settings" && !state.settings) loadSettings();
    if (tool === "backtest" && state.btLastEquity) requestAnimationFrame(() => redrawBacktestCharts());
  }

  function switchBtMode(mode) {
    state.activeBtMode = mode;
    $$(".bt-mode").forEach((b) => b.classList.toggle("active", b.dataset.bt === mode));
    ["single", "portfolio", "walkforward"].forEach((m) => {
      const f = $(`#bt-form-${m}`);
      if (!f) return;
      f.classList.toggle("active", m === mode);
      f.hidden = m !== mode;
      f.style.display = m === mode ? "" : "none";
    });
  }

  function renderSectors() {
    const grid = $("#sector-grid");
    if (!grid) return;
    const secs = state.marketData?.sectors;
    if (!Array.isArray(secs) || !secs.length) {
      grid.innerHTML = `<div class="muted">Sektör verileri yükleniyor...</div>`;
      return;
    }
    grid.innerHTML = secs
      .map((s) => {
        const cc = chgClass(s.avg_change_pct);
        return `
          <button type="button" class="sec-card" data-sec="${esc(s.sector)}">
            <div class="sec-top">
              <strong>${esc(s.sector)}</strong>
              <span class="${cc}">${esc(fmtPct(s.avg_change_pct))}</span>
            </div>
            <div class="sec-meta">${fmtInt(s.count)} Hisse · Ort. Puan ${fmtInt(s.avg_score)} · ${fmtInt(s.advancing)} Yükselen</div>
            ${s.top_symbol ? `<div class="sec-lead">Lider: ${esc(s.top_symbol)} (${esc(fmtPct(s.top_change_pct))})</div>` : ""}
          </button>`;
      })
      .join("");
  }

  function renderBacktestOutput(res, label) {
    const m = res?.metrics || res?.summary || res || {};
    const ret = num(m.total_return_pct ?? m.oos_return_pct ?? m.avg_oos_return_pct);
    const wr = num(m.win_rate_pct ?? m.win_rate);
    const dd = num(m.max_drawdown_pct);
    const sharpe = num(m.sharpe_ratio ?? m.sharpe);
    const trades = num(m.total_trades ?? m.num_trades);
    const fin = num(m.final_equity ?? m.ending_capital);

    const kpis = $("#bt-kpis");
    if (kpis) {
      kpis.innerHTML = `
        <div class="kpi-tile"><span>Toplam Getiri</span><strong class="${chgClass(ret)}">${esc(fmtPct(ret))}</strong></div>
        <div class="kpi-tile"><span>Kazanma Oranı</span><strong>${wr !== null ? `%${fmtNum(wr <= 1 && wr > 0 ? wr * 100 : wr, 1)}` : "—"}</strong></div>
        <div class="kpi-tile"><span>Max Düşüş (DD)</span><strong class="neg">${dd !== null ? `-${fmtNum(Math.abs(dd), 2)}%` : "—"}</strong></div>
        <div class="kpi-tile"><span>Sharpe Oranı</span><strong>${sharpe !== null ? fmtNum(sharpe, 2) : "—"}</strong></div>
        <div class="kpi-tile"><span>İşlem Sayısı</span><strong>${trades !== null ? fmtInt(trades) : "—"}</strong></div>
        <div class="kpi-tile"><span>Bitiş Sermayesi</span><strong>${fin !== null ? esc(fmtMoney(fin)) : "—"}</strong></div>`;
    }

    const eq = res?.equity_curve || res?.equity || null;
    const mc = res?.monte_carlo || null;
    state.btLastEquity = Array.isArray(eq) && eq.length ? eq : null;
    state.btLastMc = mc || null;

    if ($("#bt-chart-lbl")) $("#bt-chart-lbl").textContent = label || "Sermaye Eğrisi";
    const wrap = $("#bt-charts-wrap");
    setVisible(wrap, Boolean(state.btLastEquity || state.btLastMc));
    requestAnimationFrame(() => redrawBacktestCharts());
  }

  function redrawBacktestCharts() {
    const eq = state.btLastEquity;
    if (eq && eq.length) {
      const c = $("#equity-chart");
      const geom = prepCanvas(c, 180);
      if (geom) {
        const { ctx, w, h } = geom;
        const vals = eq.map((p) => num(typeof p === "object" ? (p.equity ?? p.value ?? p.close) : p, 0));
        const lo = Math.min(...vals);
        const hi = Math.max(...vals);
        const span = Math.max(1, hi - lo);
        const pad = 14;
        ctx.clearRect(0, 0, w, h);
        ctx.strokeStyle = "#38bdf8";
        ctx.lineWidth = 2;
        ctx.beginPath();
        vals.forEach((v, i) => {
          const x = pad + (i / Math.max(1, vals.length - 1)) * (w - pad * 2);
          const y = pad + ((hi - v) / span) * (h - pad * 2);
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.stroke();
      }
    }

    const mc = state.btLastMc;
    const mcLbl = $("#mc-lbl");
    const mcChart = $("#mc-chart");
    const dist = Array.isArray(mc?.final_equities) ? mc.final_equities : Array.isArray(mc?.paths) ? mc.paths : null;
    const showMc = Boolean(mc && (mc.p50 !== undefined || dist));
    setVisible(mcLbl, showMc);
    setVisible(mcChart, showMc);
    if (showMc && mcChart) {
      if (mcLbl) {
        mcLbl.textContent = mc.p50
          ? `Monte Carlo — Medyan: ${fmtMoney(mc.p50)} · %5 Alt Sınır: ${fmtMoney(mc.p5)}`
          : "Monte Carlo Simülasyonu";
      }
      const geom = prepCanvas(mcChart, 140);
      if (geom && dist && dist.length && typeof dist[0] === "number") {
        const { ctx, w, h } = geom;
        const sorted = [...dist].sort((a, b) => a - b);
        const lo = sorted[0];
        const hi = sorted[sorted.length - 1];
        const span = Math.max(1, hi - lo);
        const bins = 16;
        const counts = new Array(bins).fill(0);
        sorted.forEach((v) => {
          const idx = Math.min(bins - 1, Math.floor(((v - lo) / span) * bins));
          counts[idx]++;
        });
        const maxC = Math.max(1, ...counts);
        const bw = (w - 20) / bins;
        ctx.clearRect(0, 0, w, h);
        ctx.fillStyle = "rgba(16, 185, 129, 0.72)";
        counts.forEach((cnt, i) => {
          const bh = (cnt / maxC) * (h - 24);
          ctx.fillRect(10 + i * bw + 2, h - 10 - bh, Math.max(4, bw - 4), bh);
        });
      }
    }
  }

  async function runSingleBacktest(symOverride) {
    const sym = String(symOverride || $("#bt-sym")?.value || "THYAO").trim().toUpperCase();
    const per = $("#bt-per")?.value || "2y";
    const cap = Number($("#bt-cap")?.value || 100000);
    const btn = $("#btn-run-bt");
    if (btn) btn.disabled = true;
    try {
      const res = await api("/api/backtest", {
        method: "POST",
        body: JSON.stringify({ symbol: sym, period: per, initial_capital: cap })
      });
      renderBacktestOutput(res, `${sym} (${per}) Sermaye Eğrisi`);
    } catch (err) {
      toast(`Backtest hatası: ${err.message}`, "error");
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  async function runPortfolioBacktest() {
    const universe = $("#pbt-u")?.value || "bist30";
    const period = $("#pbt-p")?.value || "1y";
    const ppf = Number($("#pbt-ppf")?.value || 10);
    const btn = $("#btn-run-pbt");
    if (btn) btn.disabled = true;
    try {
      const res = await api("/api/backtest/portfolio", {
        method: "POST",
        body: JSON.stringify({ universe, period, max_positions: ppf })
      });
      renderBacktestOutput(res, `Portföy Backtest (${universe.toUpperCase()})`);
    } catch (err) {
      toast(`Portföy testi hatası: ${err.message}`, "error");
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  async function runWalkForward() {
    const symbol = String($("#wf-sym")?.value || "THYAO").trim().toUpperCase();
    const period = $("#wf-p")?.value || "3y";
    const btn = $("#btn-run-wf");
    if (btn) btn.disabled = true;
    try {
      const res = await api("/api/backtest/walk-forward", {
        method: "POST",
        body: JSON.stringify({ symbol, period })
      });
      renderBacktestOutput(res, `${symbol} Walk-Forward Doğrulama`);
    } catch (err) {
      toast(`Walk-forward hatası: ${err.message}`, "error");
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  async function runCorrelation() {
    const syms = String($("#corr-syms")?.value || "").trim();
    const out = $("#corr-out");
    if (!syms || !out) return;
    out.innerHTML = `<div class="muted">Korelasyon matrisi hesaplanıyor...</div>`;
    try {
      const data = await api(`/api/correlation?symbols=${encodeURIComponent(syms)}`);
      let labels = Array.isArray(data.symbols) ? data.symbols : [];
      let matrix = data.matrix;
      if (!labels.length && matrix && typeof matrix === "object" && !Array.isArray(matrix)) {
        labels = Object.keys(matrix);
        matrix = labels.map((r) => labels.map((c) => num(matrix[r]?.[c], 0)));
      }
      if (!labels.length || !Array.isArray(matrix)) {
        out.innerHTML = `<div class="muted">Korelasyon verisi oluşturulamadı.</div>`;
        return;
      }

      const rowsHtml = labels
        .map((rSym, i) => {
          const cells = labels
            .map((_, j) => {
              const v = num(matrix[i]?.[j], 0);
              const bg = v > 0.7 ? "rgba(239,68,68,0.28)" : v < 0.25 ? "rgba(16,185,129,0.24)" : "rgba(148,163,184,0.12)";
              return `<td style="background:${bg}">${fmtNum(v, 2)}</td>`;
            })
            .join("");
          return `<tr><th>${esc(rSym)}</th>${cells}</tr>`;
        })
        .join("");

      const hdr = `<tr><th></th>${labels.map((s) => `<th>${esc(s)}</th>`).join("")}</tr>`;
      out.innerHTML = `<div class="tbl-scroll"><table class="corr-tbl"><thead>${hdr}</thead><tbody>${rowsHtml}</tbody></table></div>`;
    } catch (err) {
      out.innerHTML = `<div class="neg">Hata: ${esc(err.message)}</div>`;
    }
  }

  async function loadSettings() {
    try {
      const s = await api("/api/settings");
      state.settings = s;
      if ($("#s-risk") && s.risk_per_trade_pct !== undefined) $("#s-risk").value = s.risk_per_trade_pct;
      if ($("#s-maxp") && s.max_position_pct !== undefined) $("#s-maxp").value = s.max_position_pct;
      if ($("#s-maxo") && s.max_open_positions !== undefined) $("#s-maxo").value = s.max_open_positions;
      if ($("#s-atr") && s.atr_stop_mult !== undefined) $("#s-atr").value = s.atr_stop_mult;
      if (state.activeReport) renderPlanAndSizing(state.activeReport, state.activeRegime);
    } catch {
      /* optional on boot */
    }
  }

  async function saveSettings() {
    const payload = {
      risk_per_trade_pct: Number($("#s-risk")?.value || 1),
      max_position_pct: Number($("#s-maxp")?.value || 20),
      max_open_positions: Number($("#s-maxo")?.value || 5),
      atr_stop_mult: Number($("#s-atr")?.value || 2.0)
    };
    try {
      const res = await api("/api/settings", { method: "PUT", body: JSON.stringify(payload) });
      state.settings = res;
      toast("Risk ayarları kaydedildi", "success");
    } catch (err) {
      toast(`Ayarlar kaydedilemedi: ${err.message}`, "error");
    }
  }

  /* -------------------- Event Wiring -------------------- */

  function bindEvents() {
    mqDesktop.addEventListener("change", (e) => {
      state.isDesktop = e.matches;
      renderStockList(true);
    });

    const debouncedResize = debounce(() => {
      if (state.view === "analyze" && state.activeCandles.length) drawAnalyzeCharts();
      if (state.view === "tools" && state.btLastEquity) redrawBacktestCharts();
    }, 120);
    window.addEventListener("resize", debouncedResize);

    // Navigation & Global switches
    document.addEventListener("click", (e) => {
      const navBtn = e.target.closest("[data-view]");
      if (navBtn) {
        switchView(navBtn.dataset.view);
        return;
      }
      const ccyBtn = e.target.closest("[data-ccy]");
      if (ccyBtn) {
        applyCurrency(ccyBtn.dataset.ccy);
        return;
      }
    });

    $("#theme-toggle")?.addEventListener("click", () => {
      applyTheme(state.theme === "dark" ? "light" : "dark");
    });

    // Search + instant suggest + debounced list filter
    const qInput = $("#q-search");
    const debouncedFilter = debounce(() => applyFiltersAndRender(true), 90);
    qInput?.addEventListener("input", () => {
      state.search = qInput.value.trim();
      setVisible($("#q-clear"), qInput.value.length > 0);
      renderSearchSuggest(state.search);
      debouncedFilter();
    });
    qInput?.addEventListener("keydown", (e) => {
      if (e.key === "Escape") setVisible($("#q-suggest"), false);
      if (e.key === "Enter" && state.filtered.length > 0) {
        setVisible($("#q-suggest"), false);
        openAnalyze(state.filtered[0].symbol);
      }
    });
    $("#q-clear")?.addEventListener("click", () => {
      if (qInput) qInput.value = "";
      state.search = "";
      setVisible($("#q-clear"), false);
      setVisible($("#q-suggest"), false);
      applyFiltersAndRender(true);
      qInput?.focus();
    });
    $("#q-suggest")?.addEventListener("click", (e) => {
      const item = e.target.closest("[data-sym]");
      if (item) openAnalyze(item.dataset.sym);
    });
    document.addEventListener("click", (e) => {
      if (!e.target.closest("#q-search") && !e.target.closest("#q-suggest")) {
        setVisible($("#q-suggest"), false);
      }
    });

    // Filter controls
    $("#btn-toggle-filters")?.addEventListener("click", () => {
      state.filtersOpen = !state.filtersOpen;
      setVisible($("#filter-drawer"), state.filtersOpen);
    });
    $("#btn-refresh")?.addEventListener("click", () => loadMarketData(true));
    $$("[data-qf]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.qf = btn.dataset.qf || "ALL";
        $$("[data-qf]").forEach((b) => b.classList.toggle("active", b === btn));
        applyFiltersAndRender(true);
      });
    });
    $("#f-market")?.addEventListener("change", (e) => {
      state.fMarket = e.target.value;
      applyFiltersAndRender(true);
    });
    $("#f-sector")?.addEventListener("change", (e) => {
      state.fSector = e.target.value;
      applyFiltersAndRender(true);
    });
    $("#f-sort")?.addEventListener("change", (e) => {
      state.fSort = e.target.value;
      applyFiltersAndRender(false);
    });
    $("#btn-clear-filters")?.addEventListener("click", clearAllFilters);
    $("#btn-sync-cat")?.addEventListener("click", async () => {
      try {
        toast("BIST sembol kataloğu güncelleniyor...", "info");
        await api("/api/universe/sync", { method: "POST" });
        await loadMarketData(true);
      } catch (err) {
        toast(`Katalog hatası: ${err.message}`, "error");
      }
    });

    // List & Highlights delegation
    $("#hl-strip")?.addEventListener("click", (e) => {
      const card = e.target.closest("[data-sym]");
      if (card) openAnalyze(card.dataset.sym);
    });
    $("#stock-list-container")?.addEventListener("click", (e) => {
      const row = e.target.closest("[data-sym]");
      if (row) openAnalyze(row.dataset.sym);
    });
    $("#btn-load-more")?.addEventListener("click", () => renderStockList(false));

    // Analyze view events
    $("#btn-an-go")?.addEventListener("click", () => {
      loadAnalysis($("#an-sym-input")?.value || state.activeSymbol, state.activeTf);
    });
    $("#an-sym-input")?.addEventListener("keydown", (e) => {
      if (e.key === "Enter") loadAnalysis($("#an-sym-input").value, state.activeTf);
    });
    $$(".an-tf").forEach((btn) => {
      btn.addEventListener("click", () => {
        loadAnalysis(state.activeSymbol, btn.dataset.tf || "1d");
      });
    });
    $("#cap-pills")?.addEventListener("click", (e) => {
      const pill = e.target.closest(".cap-pill[data-cap]");
      if (!pill) return;
      state.selectedCap = Number(pill.dataset.cap) || 100000;
      localStorage.setItem("bistq_cap", String(state.selectedCap));
      if (state.activeReport) renderPlanAndSizing(state.activeReport, state.activeRegime);
    });
    $("#btn-an-buy")?.addEventListener("click", async () => {
      if (!state.activeReport) return;
      const sz = computePositionSizing(state.activeReport, state.activeRegime);
      const shares = Math.max(1, sz.shares || 1);
      try {
        await api("/api/portfolio/buy", {
          method: "POST",
          body: JSON.stringify({ symbol: state.activeReport.symbol, shares })
        });
        toast(`${state.activeReport.symbol} (${shares} lot) sanal portföye eklendi`, "success");
      } catch (err) {
        toast(`Alım eklenemedi: ${err.message}`, "error");
      }
    });
    $("#btn-an-bt")?.addEventListener("click", () => {
      const sym = state.activeReport?.symbol || state.activeSymbol;
      if ($("#bt-sym")) $("#bt-sym").value = sym;
      switchView("tools");
      switchTool("backtest");
      switchBtMode("single");
      runSingleBacktest(sym);
    });

    // Pointer scrubbing on price chart
    const pChart = $("#price-chart");
    pChart?.addEventListener("pointerdown", (e) => {
      pChart.setPointerCapture?.(e.pointerId);
      updateChartScrub(e.clientX);
    });
    pChart?.addEventListener("pointermove", (e) => {
      if (e.buttons || e.pointerType === "mouse") updateChartScrub(e.clientX);
    });
    pChart?.addEventListener("pointerleave", () => {
      state.scrubIdx = -1;
      if ($("#chart-tip")) $("#chart-tip").textContent = "Dokun/sürükle: OHLCV";
      drawAnalyzeCharts();
    });

    // Portfolio events
    $("#btn-pf-refresh")?.addEventListener("click", async () => {
      try {
        const res = await api("/api/portfolio/refresh?auto_execute=true", { method: "POST" });
        state.portfolio = res;
        renderPortfolio(res);
        toast("Portföy fiyatları ve stop/TP kontrolleri güncellendi", "success");
      } catch (err) {
        toast(`Güncelleme hatası: ${err.message}`, "error");
      }
    });
    $("#btn-pf-reset")?.addEventListener("click", async () => {
      if (!window.confirm("Sanal portföy sıfırlansın mı?")) return;
      try {
        const res = await api("/api/portfolio/reset", { method: "POST" });
        state.portfolio = res;
        renderPortfolio(res);
        toast("Sanal portföy sıfırlandı", "info");
      } catch (err) {
        toast(`Sıfırlama hatası: ${err.message}`, "error");
      }
    });
    $("#pf-pos-list")?.addEventListener("click", async (e) => {
      const openBtn = e.target.closest("[data-open-sym]");
      if (openBtn) {
        openAnalyze(openBtn.dataset.openSym);
        return;
      }
      const sellBtn = e.target.closest("[data-sell-sym]");
      if (sellBtn) {
        try {
          const res = await api("/api/portfolio/sell", {
            method: "POST",
            body: JSON.stringify({
              symbol: sellBtn.dataset.sellSym,
              shares: Number(sellBtn.dataset.sellSh || 0) || undefined
            })
          });
          state.portfolio = res;
          renderPortfolio(res);
          toast(`${sellBtn.dataset.sellSym} satışı gerçekleştirildi`, "success");
        } catch (err) {
          toast(`Satış hatası: ${err.message}`, "error");
        }
      }
    });

    // Tools events
    $$(".tool-tab").forEach((b) => b.addEventListener("click", () => switchTool(b.dataset.tool)));
    $$(".bt-mode").forEach((b) => b.addEventListener("click", () => switchBtMode(b.dataset.bt)));
    $("#sector-grid")?.addEventListener("click", (e) => {
      const card = e.target.closest("[data-sec]");
      if (!card) return;
      state.fSector = card.dataset.sec;
      if ($("#f-sector")) $("#f-sector").value = state.fSector;
      state.filtersOpen = true;
      setVisible($("#filter-drawer"), true);
      switchView("market");
      applyFiltersAndRender(true);
    });

    $("#btn-run-bt")?.addEventListener("click", () => runSingleBacktest());
    $("#btn-run-pbt")?.addEventListener("click", runPortfolioBacktest);
    $("#btn-run-wf")?.addEventListener("click", runWalkForward);
    $("#btn-corr")?.addEventListener("click", runCorrelation);
    $("#btn-save-set")?.addEventListener("click", saveSettings);

    $("#btn-eod-now")?.addEventListener("click", async () => {
      try {
        const res = await api("/api/report/eod?universe=bist30");
        if ($("#tg-out")) $("#tg-out").textContent = res.report || res.text || JSON.stringify(res, null, 2);
        toast("Gün sonu özeti hazırlandı", "success");
      } catch (err) {
        toast(`Özet hatası: ${err.message}`, "error");
      }
    });

    $("#btn-tg-run")?.addEventListener("click", async () => {
      const cmd = $("#tg-cmd")?.value?.trim();
      if (!cmd) return;
      if ($("#tg-out")) $("#tg-out").textContent = "Komut çalıştırılıyor...";
      try {
        const res = await api("/api/telegram/command", {
          method: "POST",
          body: JSON.stringify({ command: cmd })
        });
        $("#tg-out").textContent = res.reply || res.text || res.output || res.message || JSON.stringify(res, null, 2);
      } catch (err) {
        $("#tg-out").textContent = `Hata: ${err.message}`;
      }
    });
  }

  /* -------------------- Bootstrap -------------------- */

  function init() {
    const tg = initTelegram();
    const savedTheme = localStorage.getItem("bistq_theme") || tg?.colorScheme || "dark";
    applyTheme(savedTheme);
    applyCurrency(state.ccy);
    setVisible($("#filter-drawer"), false);
    setVisible($("#q-clear"), false);
    setVisible($("#q-suggest"), false);
    switchBtMode("single");
    bindEvents();

    // Instant SWR cache paint (<5ms)
    const cached = readMarketCache();
    if (cached) {
      hydrateMarketData(cached.data);
      const age = Date.now() - (cached.ts || 0);
      loadMarketData(age > CACHE_TTL_MS && false);
    } else {
      loadMarketData(false);
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
