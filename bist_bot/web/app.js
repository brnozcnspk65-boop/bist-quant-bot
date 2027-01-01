/* BIST Quant Terminal v6.2 — Adaptive Self-Learning, Sector Rotation, Trailing Stop + Portfolio Doctor & Dividend/Earnings Radar */
(() => {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  const CACHE_KEY = "bistq_mkt_v754";
  const FAV_STORAGE_KEY = "bistq_favs_v40";

  let _bootDismissed = false;
  const _bootStartTime = window.performance ? window.performance.now() : Date.now();

  function updateBootTelemetry(pct, text, stageDone = null) {
    const fill = $("#boot-progress-fill");
    const stText = $("#boot-status-text");
    const tmText = $("#boot-timer-text");
    if (fill) fill.style.width = `${Math.min(100, Math.max(0, pct))}%`;
    if (stText && text) stText.textContent = text;
    if (tmText) {
      const elapsed = Math.round((window.performance ? window.performance.now() : Date.now()) - _bootStartTime);
      tmText.textContent = `${elapsed} ms`;
    }
    if (stageDone) {
      const b = $(`#stage-${stageDone}`);
      if (b) {
        b.classList.remove("active");
        b.classList.add("ready");
      }
    }
  }

  function dismissBootOverlay() {
    if (_bootDismissed) return;
    _bootDismissed = true;
    updateBootTelemetry(100, "Hazır!", "screener");
    const overlay = $("#bootOverlay");
    if (overlay) {
      overlay.classList.add("hidden");
      setTimeout(() => { try { overlay.remove(); } catch(e) {} }, 350);
    }
  }
  window.dismissBootOverlay = dismissBootOverlay;
  setTimeout(() => dismissBootOverlay(), 3200);
  const FAV_META_KEY = "bistq_favmeta_v61";
  const FAV_NOTES_KEY = "bistq_favnotes_v77";
  const CACHE_TTL_OPEN_MS = 18 * 1000;
  const CACHE_TTL_CLOSED_MS = 180 * 1000;
  const BATCH_SIZE = 30;
  const AVATAR_TONES = [
    ["47,129,247", "#58a6ff", "#1d4ed8"],
    ["16,185,129", "#34d399", "#047857"],
    ["245,158,11", "#fbbf24", "#b45309"],
    ["6,182,212", "#22d3ee", "#0e7490"],
    ["239,68,68", "#f87171", "#b91c1c"],
    ["20,184,166", "#2dd4bf", "#0f766e"],
    ["249,115,22", "#fb923c", "#c2410c"],
    ["100,116,139", "#cbd5e1", "#334155"]
  ];

  const mqDesktop = window.matchMedia("(min-width: 768px)");

  function loadLocalFavs() {
    try {
      const arr = JSON.parse(localStorage.getItem(FAV_STORAGE_KEY) || "[]");
      return new Set(Array.isArray(arr) ? arr.map((s) => String(s).toUpperCase()) : []);
    } catch {
      return new Set();
    }
  }

  function loadLocalFavMeta() {
    const m = new Map();
    try {
      const obj = JSON.parse(localStorage.getItem(FAV_META_KEY) || "{}");
      if (obj && typeof obj === "object") {
        for (const [k, v] of Object.entries(obj)) {
          if (v && typeof v === "object") {
            m.set(String(k).toUpperCase(), {
              added_price: Number.isFinite(Number(v.added_price)) ? Number(v.added_price) : null,
              added_at_str: v.added_at_str || ""
            });
          }
        }
      }
    } catch {
      /* ignore */
    }
    return m;
  }

  function loadLocalFavNotes() {
    try {
      const obj = JSON.parse(localStorage.getItem(FAV_NOTES_KEY) || "{}");
      if (obj && typeof obj === "object") {
        for (const [k, v] of Object.entries(obj)) {
          state.favNotes.set(String(k).toUpperCase(), String(v));
        }
      }
    } catch { /* ignore */ }
  }

  function saveLocalFavNotes() {
    try {
      const obj = Object.fromEntries(state.favNotes);
      localStorage.setItem(FAV_NOTES_KEY, JSON.stringify(obj));
    } catch { /* ignore */ }
  }

  function updateNoteBadges() {
    $$("[data-sym]").forEach((el) => {
      const sym = el.dataset.sym;
      const hasNote = state.favNotes.has(sym);
      let badge = el.querySelector(".note-badge");
      if (hasNote) {
        if (!badge) {
          badge = document.createElement("span");
          badge.className = "note-badge";
          badge.textContent = "N";
          const target = el.querySelector(".sym-avatar") || el.querySelector(".brand-row") || el.firstChild;
          if (target) target.appendChild(badge);
        }
        badge.title = state.favNotes.get(sym);
      } else if (badge) {
        badge.remove();
      }
    });
  }

  const state = {
    view: "market",
    ccy: localStorage.getItem("bistq_ccy") === "USD" ? "USD" : "TRY",
    theme: "dark",
    chatId: "default",
    liveEnabled: localStorage.getItem("bistq_live") !== "0",
    marketOpen: true,
    refreshIntervalMs: 15000,
    liveTimer: 0,
    sseSource: null,
    pwaPrompt: null,
    pollBusy: false,
    marketData: null,
    items: [],
    itemMap: new Map(),
    favorites: loadLocalFavs(),
    favMeta: loadLocalFavMeta(),
    favNotes: new Map(),
    alphaOpen: false,
    catTab: "dividends",
    catalystsData: null,
    alerts: [],
    hlTab: "BUY",
    filtered: [],
    renderedCount: 0,
    isDesktop: mqDesktop.matches,
    qf: "ALL",
    fMarket: "ALL",
    fSector: "ALL",
    fSort: "score_desc",
    search: "",
    filtersOpen: false,
    activePreset: "ALL",
    terminalViewMode: localStorage.getItem("bistq_vmode") || "standard",
    macroData: null,
    allItems: [],
    activeSymbol: "THYAO",
    activeTf: "1d",
    analyzeCache: new Map(),
    activeReport: null,
    activeRegime: null,
    activeCandles: [],
    activeMarkers: [],
    activeXuRel: [],
    selectedCap: Number(localStorage.getItem("bistq_cap")) || 250000,
    portfolio: null,
    activeTool: "sectors",
    activeBtMode: "single",
    settings: null,
    isRefreshing: false,
    btLastEquity: null,
    btLastMc: null,
    chartGeom: null,
    scrubIdx: -1,
    scrubRaf: 0,
    tvOverlays: { ema: true, st: true, markers: true, rs: false, plan: true, vol: true },
    tv: {
      chart: null,
      candles: null,
      volume: null,
      ema21: null,
      ema50: null,
      supertrend: null,
      rsLine: null,
      priceLines: [],
      ro: null,
      lastBarTime: null
    }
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

  function safeTelegramHtml(rawHtml) {
    const escaped = esc(rawHtml || "");
    return escaped
      .replace(/&lt;(\/?)(b|strong|i|code)&gt;/gi, "<$1$2>")
      .replace(/\n/g, "<br>");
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
    if (["STRONG_BUY", "BUY", "HOLD", "SELL", "STRONG_SELL", "MEAN_REVERSION"].includes(s)) return s;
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

  function symAvatarStyle(sym) {
    let hash = 0;
    const s = String(sym || "BIST");
    for (let i = 0; i < s.length; i++) {
      hash = ((hash << 5) - hash + s.charCodeAt(i)) | 0;
    }
    const [rgb, darkInk, lightInk] = AVATAR_TONES[Math.abs(hash) % AVATAR_TONES.length];
    const isLight = state.theme === "light";
    const alpha = isLight ? "0.11" : "0.14";
    const ink = isLight ? lightInk : darkInk;
    return `background:rgba(${rgb},${alpha});color:${ink};border-color:rgba(${rgb},0.22)`;
  }

  function symInitials(sym) {
    const clean = String(sym || "").replace(/\.IS$/i, "").trim();
    return clean.slice(0, 3) || "BST";
  }

  function buildSparkSeries(it) {
    if (Array.isArray(it?.spark) && it.spark.length >= 4) {
      const clean = it.spark.map((v) => num(v)).filter((v) => v !== null && v > 0);
      if (clean.length >= 4) return clean;
    }
    const px = num(it?.price, 100);
    const chg = num(it?.change_pct, 0);
    const p1w = num(it?.perf_1w_pct, chg * 1.6);
    const p1m = num(it?.perf_1m_pct, p1w * 1.4);
    const prev = px / Math.max(0.2, 1 + chg / 100);
    const w1 = px / Math.max(0.2, 1 + p1w / 100);
    const m1 = px / Math.max(0.2, 1 + p1m / 100);
    const e20 = num(it?.ema20, (w1 + px) / 2);
    const sym = String(it?.symbol || "B");
    let h = 0;
    for (let i = 0; i < sym.length; i++) h = ((h << 5) - h + sym.charCodeAt(i)) | 0;
    const jitter = (idx) => {
      const s = Math.sin((h + idx * 17) * 1.37);
      return 1 + s * 0.012;
    };
    const mid1 = (m1 * 0.65 + e20 * 0.35) * jitter(1);
    const mid2 = (m1 * 0.3 + e20 * 0.7) * jitter(2);
    const mid3 = (e20 * 0.55 + w1 * 0.45) * jitter(3);
    const mid4 = (w1 * 0.6 + prev * 0.4) * jitter(4);
    const mid5 = (w1 * 0.25 + prev * 0.75) * jitter(5);
    return [m1, mid1, mid2, mid3, w1, mid4, mid5, prev, px];
  }

  function buildSparkSvg(it, w = 60, h = 28, prefix = "m", extraCls = "") {
    const pts = buildSparkSeries(it);
    const lo = Math.min(...pts);
    const hi = Math.max(...pts);
    const span = Math.max(hi - lo, Math.abs(pts[pts.length - 1]) * 0.004, 1e-6);
    const padY = 3;
    const drawH = h - padY * 2;
    const stepX = w / Math.max(1, pts.length - 1);
    const coords = pts.map((v, i) => {
      const x = +(i * stepX).toFixed(1);
      const y = +(padY + ((hi - v) / span) * drawH).toFixed(1);
      return [x, y];
    });
    const lineD = coords.map(([x, y], i) => `${i === 0 ? "M" : "L"}${x} ${y}`).join(" ");
    const areaD = `${lineD} L${w} ${h} L0 ${h} Z`;

    const chg = num(it?.change_pct, pts[pts.length - 1] - pts[0]);
    const isUp = chg > 0.0001;
    const isDown = chg < -0.0001;
    const stroke = isUp ? "#10b981" : isDown ? "#ff4558" : "#788498";
    const gid = `sg-${prefix}-${String(it?.symbol || "x").replace(/[^a-zA-Z0-9]/g, "")}`;
    return `<svg class="spark-svg ${extraCls}" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none" aria-hidden="true"><defs><linearGradient id="${gid}" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="${stroke}" stop-opacity="0.28"/><stop offset="100%" stop-color="${stroke}" stop-opacity="0"/></linearGradient></defs><path d="${areaD}" fill="url(#${gid})"/><path d="${lineD}" fill="none" stroke="${stroke}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
  }

  function flashTick(el, delta) {
    if (!el || Math.abs(delta) < 1e-4) return;
    el.classList.remove("tick-up", "tick-down");
    void el.offsetWidth;
    el.classList.add(delta > 0 ? "tick-up" : "tick-down");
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
    const controller = typeof AbortController !== "undefined" ? new AbortController() : null;
    const timeoutMs = opts.timeoutMs || 22000;
    const timer = controller ? setTimeout(() => controller.abort(), timeoutMs) : 0;
    try {
      const res = await fetch(url, {
        headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
        cache: "no-store",
        signal: controller ? controller.signal : undefined,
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
    } catch (err) {
      if (err && err.name === "AbortError") {
        throw new Error("Sunucu yanıt süresi aşıldı, tekrar deneyin");
      }
      throw err;
    } finally {
      clearTimeout(timer);
    }
  }

  /* -------------------- Watchlist & Alerts Sync -------------------- */

  function saveLocalFavs() {
    try {
      localStorage.setItem(FAV_STORAGE_KEY, JSON.stringify(Array.from(state.favorites)));
      const metaObj = {};
      state.favMeta.forEach((v, k) => {
        if (state.favorites.has(k)) metaObj[k] = v;
      });
      localStorage.setItem(FAV_META_KEY, JSON.stringify(metaObj));
    } catch {
      /* ignore */
    }
  }

  function getFavEntryInfo(sym, currentPrice = null) {
    const clean = String(sym || "").trim().toUpperCase();
    if (!state.favorites.has(clean)) return null;
    const meta = state.favMeta.get(clean);
    const addedPx = num(meta?.added_price);
    if (!addedPx || addedPx <= 0) return null;
    const curPx = num(currentPrice, num(state.itemMap.get(clean)?.price));
    const diffPct = curPx && curPx > 0 ? ((curPx - addedPx) / addedPx) * 100 : null;
    return {
      addedPx,
      diffPct,
      addedAtStr: meta?.added_at_str || ""
    };
  }

  function favEntryBadgeHtml(sym, currentPrice = null) {
    const info = getFavEntryInfo(sym, currentPrice);
    if (!info) return "";
    const cls = info.diffPct !== null && Math.abs(info.diffPct) >= 0.05 ? (info.diffPct > 0 ? "pos" : "neg") : "";
    const pctTxt = info.diffPct !== null ? ` (${fmtPct(info.diffPct)})` : "";
    return `<span class="fav-entry-pill mono ${cls}">★ Kayıt ${esc(fmtPx(info.addedPx))}${esc(pctTxt)}</span>`;
  }

  async function syncWatchlistFromServer() {
    try {
      const res = await api(`/api/watchlist?chat_id=${encodeURIComponent(state.chatId)}`);
      if (Array.isArray(res.items)) {
        res.items.forEach((it) => {
          const sym = String(it?.symbol || "").toUpperCase();
          if (!sym) return;
          state.favorites.add(sym);
          const px = num(it.added_price);
          if (px && px > 0) {
            state.favMeta.set(sym, {
              added_price: px,
              added_at_str: it.added_at_str || ""
            });
          }
        });
      }
      if (Array.isArray(res.symbols)) {
        res.symbols.forEach((s) => state.favorites.add(String(s).toUpperCase()));
      }
      const notesRes = await api(`/api/favorites/notes?chat_id=${encodeURIComponent(state.chatId)}`);
      if (notesRes.notes) {
        Object.entries(notesRes.notes).forEach(([s, n]) => state.favNotes.set(s, n));
        saveLocalFavNotes();
      }
      saveLocalFavs();
      updateQuickCounts();
      updateAnalyzeFavButton();
      updateNoteBadges();
      updateAnalyzeFavButton();
      if (state.hlTab === "FAV") renderHighlights();
      if (state.items.length) renderStockList(true);
    } catch {
      /* keep localStorage favorites */
    }
  }

  async function toggleFavorite(sym) {
    const clean = String(sym || "").trim().toUpperCase();
    if (!clean) return;
    const wasFav = state.favorites.has(clean);
    const liveItem = state.itemMap.get(clean);
    const curPx = num(
      liveItem?.price,
      state.activeReport?.symbol === clean ? num(state.activeReport?.price) : null
    );

    if (wasFav) {
      state.favorites.delete(clean);
      state.favMeta.delete(clean);
    } else {
      state.favorites.add(clean);
      if (curPx && curPx > 0) {
        state.favMeta.set(clean, {
          added_price: curPx,
          added_at_str: new Date().toLocaleDateString("tr-TR")
        });
      }
    }
    saveLocalFavs();
    updateQuickCounts();
    updateAnalyzeFavButton();

    // Update visible star icons & re-render list cleanly so entry price badge appears/hides immediately
    const safeSym = CSS.escape ? CSS.escape(clean) : clean;
    $$(`[data-fav-sym="${safeSym}"]`).forEach((b) => {
      b.classList.toggle("active", !wasFav);
      b.textContent = !wasFav ? "★" : "☆";
    });
    if (state.hlTab === "FAV") renderHighlights();
    if (state.qf === "FAV") {
      applyFiltersAndRender(false);
    } else if (state.items.length) {
      renderStockList(true);
    }
    updateNoteBadges();

    const pxNote = !wasFav && curPx && curPx > 0 ? ` (${fmtPx(curPx)})` : "";
    toast(
      wasFav ? `${clean} favorilerden çıkarıldı` : `⭐ ${clean}${pxNote} takip listene eklendi`,
      wasFav ? "info" : "success"
    );

    try {
      if (wasFav) {
        await api(`/api/watchlist/${encodeURIComponent(clean)}?chat_id=${encodeURIComponent(state.chatId)}`, {
          method: "DELETE"
        });
      } else {
        const res = await api("/api/watchlist", {
          method: "POST",
          body: JSON.stringify({
            symbol: clean,
            chat_id: state.chatId,
            ...(curPx && curPx > 0 ? { price: curPx } : {})
          })
        });
        if (Array.isArray(res?.items)) {
          const match = res.items.find((x) => String(x?.symbol || "").toUpperCase() === clean);
          if (match && num(match.added_price) > 0) {
            state.favMeta.set(clean, {
              added_price: Number(match.added_price),
              added_at_str: match.added_at_str || ""
            });
            saveLocalFavs();
            updateAnalyzeFavButton();
          }
        }
      }
    } catch {
      /* localStorage remains synced */
    }
  }

  function updateAnalyzeFavButton() {
    const btn = $("#btn-an-fav");
    const isFav = state.favorites.has(state.activeSymbol);
    if (btn) {
      btn.classList.toggle("is-fav", isFav);
      btn.textContent = isFav ? "★" : "☆";
      btn.title = isFav ? "Favorilerden çıkar" : "Favorilere ekle";
    }
    const metaEl = $("#an-fav-meta");
    if (metaEl) {
      const curPx =
        state.activeReport?.symbol === state.activeSymbol
          ? num(state.activeReport?.price)
          : num(state.itemMap.get(state.activeSymbol)?.price);
      const info = getFavEntryInfo(state.activeSymbol, curPx);
      if (info) {
        const cls = info.diffPct !== null && Math.abs(info.diffPct) >= 0.05 ? (info.diffPct > 0 ? "pos" : "neg") : "";
        const pctTxt = info.diffPct !== null ? ` (${fmtPct(info.diffPct)})` : "";
        metaEl.className = `fav-entry-pill mono ${cls}`;
        metaEl.textContent = `★ Favori Kayıt: ${fmtPx(info.addedPx)}${pctTxt}`;
        setVisible(metaEl, true);
      } else {
        setVisible(metaEl, false);
      }
    }
  }

  async function loadAlerts() {
    try {
      const res = await api(`/api/alerts?chat_id=${encodeURIComponent(state.chatId)}`);
      state.alerts = Array.isArray(res.alerts) ? res.alerts : [];
      renderAlerts();
    } catch {
      /* ignore */
    }
  }

  function renderAlerts() {
    const activeCount = state.alerts.filter((a) => a.active).length;
    if ($("#al-badge")) $("#al-badge").textContent = String(activeCount);

    const listEl = $("#alerts-list");
    if (!listEl) return;
    if (!state.alerts.length) {
      listEl.innerHTML = `<div class="empty-msg">Henüz alarm eklenmedi. Yukarıdan veya hisse detay ekranındaki 🔔 butonundan alarm kurabilirsin.</div>`;
      return;
    }
    listEl.innerHTML = state.alerts
      .map((a) => {
        const tgt = a.target_value ? ` · Hedef <strong>₺${fmtNum(a.target_value, 2)}</strong>` : "";
        const hitTxt = !a.active && a.triggered_price ? ` · Tetiklendi: ₺${fmtNum(a.triggered_price, 2)} (${esc(a.triggered_at_str || "")})` : "";
        const noteTxt = a.note ? ` · ${esc(a.note)}` : "";
        return `
          <div class="al-card">
            <div style="min-width:0">
              <div class="al-top">
                <button type="button" class="link-sym" data-open-sym="${esc(a.symbol)}">${esc(a.symbol)}</button>
                <span class="al-status ${a.active ? "on" : "hit"}">${a.active ? "Aktif" : "Tetiklendi"}</span>
                <span style="font-size:12.5px;font-weight:600">${esc(a.condition_tr || a.condition)}</span>
              </div>
              <div class="al-meta">${tgt}${hitTxt}${noteTxt}</div>
            </div>
            <button type="button" class="btn-mini" data-del-alert="${a.id}">Sil</button>
          </div>`;
      })
      .join("");
  }

  async function createAlertFromParams(symbol, condition, targetValue, note = "") {
    const clean = String(symbol || "").trim().toUpperCase();
    if (!clean) {
      toast("Geçerli bir hisse sembolü girin", "error");
      return false;
    }
    const needsPrice = condition === "PRICE_ABOVE" || condition === "PRICE_BELOW";
    const px = needsPrice ? Number(targetValue) : null;
    if (needsPrice && (!Number.isFinite(px) || px <= 0)) {
      toast("Fiyat alarmı için geçerli bir hedef fiyat girin", "error");
      return false;
    }
    try {
      await api("/api/alerts", {
        method: "POST",
        body: JSON.stringify({
          symbol: clean,
          condition,
          target_value: px,
          note: note || "",
          chat_id: state.chatId
        })
      });
      toast(`🔔 ${clean} alarmı kaydedildi (Telegram bildirim aktif)`, "success");
      await loadAlerts();
      return true;
    } catch (err) {
      toast(`Alarm eklenemedi: ${err.message}`, "error");
      return false;
    }
  }

  /* -------------------- Live Status & Polling Loop -------------------- */

  function extractClock(asOfStr) {
    const m = String(asOfStr || "").match(/(\d{2}:\d{2}(?::\d{2})?)/);
    return m ? m[1] : "";
  }

  function updateLivePill(meta = null) {
    if (meta && typeof meta.market_open === "boolean") {
      state.marketOpen = meta.market_open;
    }
    if (meta && num(meta.refresh_interval_sec) > 0) {
      state.refreshIntervalMs = Math.max(8000, num(meta.refresh_interval_sec) * 1000);
    }

    const btn = $("#btn-live-toggle");
    const lbl = $("#live-lbl");
    if (!btn || !lbl) return;

    const src = String(meta?.source || state.marketData?.source || "");
    const clk = extractClock(meta?.as_of || state.marketData?.as_of);

    btn.classList.remove("is-live", "is-paused", "is-closed");
    if (!state.liveEnabled) {
      btn.classList.add("is-paused");
      lbl.textContent = "DURAKLATILDI";
    } else if (src.includes("demo")) {
      btn.classList.add("is-paused");
      lbl.textContent = "DEMO YEDEK";
    } else if (state.marketOpen) {
      btn.classList.add("is-live");
      lbl.textContent = clk ? `CANLI · ${clk}` : "CANLI";
    } else {
      btn.classList.add("is-closed");
      lbl.textContent = clk ? `KAPALI · ${clk}` : "SEANS DIŞI";
    }
  }

  function stopMarketSse() {
    if (state.sseSource) {
      try {
        state.sseSource.close();
      } catch {
        /* ignore */
      }
      state.sseSource = null;
    }
  }

  function startMarketSse() {
    if (state.sseSource || !state.liveEnabled || document.hidden || state.view !== "market") return;
    if (typeof EventSource === "undefined" || !state.items.length) return;
    try {
      const es = new EventSource("/api/stream/ticks");
      state.sseSource = es;
      es.addEventListener("ticks", (ev) => {
        try {
          const tickData = JSON.parse(ev.data);
          applyMarketTicksPayload(tickData);
        } catch {
          /* ignore malformed event */
        }
      });
      es.onerror = () => {
        stopMarketSse();
        scheduleLivePolling();
      };
    } catch {
      stopMarketSse();
    }
  }

  function scheduleLivePolling() {
    clearTimeout(state.liveTimer);
    stopMarketSse();
    if (!state.liveEnabled || document.hidden) {
      return;
    }
    const delay = state.marketOpen ? Math.max(12000, state.refreshIntervalMs) : 45000;
    state.liveTimer = setTimeout(async () => {
      await runLivePollCycle();
      scheduleLivePolling();
    }, delay);
  }

  async function runLivePollCycle() {
    if (state.pollBusy || !state.liveEnabled || document.hidden) return;
    if (state.view === "tools") return;
    state.pollBusy = true;
    try {
      if (state.view === "market") {
        await pollMarketTicks();
      } else if (state.view === "analyze" && state.activeSymbol) {
        await pollActiveAnalyzeQuote();
      } else if (state.view === "portfolio") {
        await loadPortfolio(true);
      }
    } catch {
      /* keep silent on transient network glitches */
    } finally {
      state.pollBusy = false;
    }
  }

  function applyMarketTicksPayload(tickData) {
    if (!tickData || !tickData.ticks) return;
    const incomingIsDemo = String(tickData.source || "").includes("demo");
    const currentIsLive = Boolean(state.marketData && !String(state.marketData.source || "").includes("demo"));
    if (incomingIsDemo && currentIsLive) return;

    if (state.marketData) {
      state.marketData.as_of = tickData.as_of;
      state.marketData.as_of_epoch = tickData.as_of_epoch;
      state.marketData.market_open = tickData.market_open;
      state.marketData.refresh_interval_sec = tickData.refresh_interval_sec;
      state.marketData.source = tickData.source;
      state.marketData.usdtry_rate = tickData.usdtry_rate;
      state.marketData.regime = tickData.regime;
      state.marketData.full_breadth = tickData.full_breadth;
      state.marketData.counts = tickData.counts;
      if (!incomingIsDemo) writeMarketCache(state.marketData);
    }

    renderMarketPulse(tickData);
    updateLivePill(tickData);
    if (tickData?.global_macro) renderGlobalMacroStrip(tickData.global_macro);

    const ticks = tickData.ticks;
    for (const [sym, arr] of Object.entries(ticks)) {
      const it = state.itemMap.get(sym);
      if (!it || !Array.isArray(arr)) continue;
      const [px, pxUsd, chg, score, sig, sigTr, rsi, mrTrig] = arr;
      const prevPx = num(it.price, px);
      const delta = px - prevPx;

      it.price = px;
      it.price_usd = pxUsd;
      it.change_pct = chg;
      it.composite_score = score;
      it.signal = sig;
      it.signal_tr = sigTr;
      it.rsi = rsi;
      if (it.mean_reversion) it.mean_reversion.triggered = Boolean(mrTrig);

      patchVisibleSymbolRow(sym, it, delta);
    }

    updateQuickCounts();
    if ($("#list-asof") && tickData.as_of) {
      $("#list-asof").textContent = `Güncel: ${tickData.as_of}`;
    }
  }

  async function pollMarketTicks() {
    if (!state.items.length) {
      await loadMarketData(true, true);
      return;
    }
    const tickData = await api("/api/screener/ticks");
    applyMarketTicksPayload(tickData);
  }

  function patchVisibleSymbolRow(sym, it, delta) {
    const safeSym = CSS.escape ? CSS.escape(sym) : sym;
    const rows = $$(`[data-sym="${safeSym}"]`);
    if (!rows.length) return;
    const sc = sigClass(it.signal);
    const cc = chgClass(it.change_pct);
    const pxStr = fmtPx(it.price, it.price_usd);
    const chgStr = fmtPct(it.change_pct);
    const sigStr = sigLabel(it);
    const scoreStr = fmtInt(it.composite_score);

    for (const row of rows) {
      const mPx = $(".m-px", row) || $(".hl-px", row) || $(".tbl-px", row);
      if (mPx && mPx.textContent !== pxStr) {
        mPx.textContent = pxStr;
        flashTick(row, delta);
      }
      const mChg = $(".m-chg", row) || $(".hl-chg", row) || $(".tbl-chg", row);
      if (mChg) {
        mChg.textContent = chgStr;
        mChg.className = `${mChg.classList.contains("hl-chg") ? "hl-chg" : mChg.classList.contains("tbl-chg") ? "tbl-chg tbl-chg-pill" : "m-chg"} ${cc}`;
      }
      const mSig = $(".sig-pill", row);
      if (mSig) {
        mSig.className = `sig-pill ${sc}`;
        mSig.textContent = sigStr;
      }
      const mSc = $(".m-sc", row) || $(".hl-score", row) || $(".tbl-sc", row);
      if (mSc) {
        mSc.textContent = mSc.classList.contains("tbl-sc") ? scoreStr : `${scoreStr}p`;
      }
      const tblRsi = $(".tbl-rsi", row);
      if (tblRsi && it.rsi !== undefined && it.rsi !== null) {
        tblRsi.textContent = fmtNum(it.rsi, 0);
      }
    }
  }

  async function pollActiveAnalyzeQuote() {
    const clean = state.activeSymbol;
    if (!clean) return;
    const q = await api(`/api/quote/${encodeURIComponent(clean)}?refresh=true`);
    if (!q || !q.price || state.activeSymbol !== clean) return;

    updateLivePill(q);
    if (state.marketData && q.usdtry_rate) {
      state.marketData.usdtry_rate = q.usdtry_rate;
    }

    const r = state.activeReport;
    if (!r || r.symbol !== clean) return;

    const delta = num(q.price, r.price) - num(r.price, q.price);
    r.price = q.price;
    if (q.price_usd !== undefined) r.price_usd = q.price_usd;
    if (q.change_pct !== undefined) r.change_pct = q.change_pct;
    if (q.trade_plan) r.trade_plan = { ...r.trade_plan, ...q.trade_plan };

    const pxEl = $("#an-px");
    if (pxEl) {
      pxEl.textContent = fmtPx(r.price, r.price_usd);
      flashTick(pxEl, delta);
    }
    const chgEl = $("#an-chg");
    if (chgEl) {
      chgEl.textContent = fmtPct(r.change_pct);
      chgEl.className = `mono an-chg-pill ${chgClass(r.change_pct)}`;
    }
    const subEl = $("#an-sub");
    if (subEl) {
      const clk = extractClock(q.as_of);
      const parts = [
        r.sector,
        r.submarket_tr || r.submarket,
        r.confidence !== undefined ? `Güven %${fmtNum(r.confidence, 0)}` : "",
        q.rsi !== undefined ? `RSI ${fmtNum(q.rsi, 1)}` : "",
        clk ? `Canlı ${clk}` : ""
      ].filter(Boolean);
      subEl.textContent = parts.join(" · ");
    }

    renderPlanAndSizing(r, state.activeRegime);

    if (state.activeCandles.length) {
      const last = state.activeCandles[state.activeCandles.length - 1];
      last.close = q.price;
      if (num(q.high) > num(last.high, 0)) last.high = q.high;
      if (num(q.low) > 0 && num(q.low) < num(last.low, Infinity)) last.low = q.low;
      if (num(q.volume) > 0) last.volume = q.volume;
      if (num(q.rsi) !== null) last.rsi = q.rsi;
      updateLiveLastCandle(last);
    }
  }

  /* -------------------- Theme & Shell -------------------- */

  const ICON_SUN_SVG = '<svg class="ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v2"/><path d="M12 20v2"/><path d="m4.93 4.93 1.41 1.41"/><path d="m17.66 17.66 1.41 1.41"/><path d="M2 12h2"/><path d="M20 12h2"/><path d="m6.34 17.66-1.41 1.41"/><path d="m19.07 4.93-1.41 1.41"/></svg>';
  const ICON_MOON_SVG = '<svg class="ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>';

  function initTelegram() {
    const tg = window.Telegram?.WebApp;
    if (!tg) return null;
    try {
      tg.ready();
      tg.expand();
      const uid = tg.initDataUnsafe?.user?.id;
      if (uid) state.chatId = String(uid);
      if (tg.setHeaderColor) {
        tg.setHeaderColor(state.theme === "dark" ? "#050608" : "#f6f7f9");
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
    const metaTheme = document.querySelector('meta[name="theme-color"]');
    if (metaTheme) metaTheme.setAttribute("content", state.theme === "dark" ? "#050608" : "#f6f7f9");
    try {
      window.Telegram?.WebApp?.setHeaderColor?.(state.theme === "dark" ? "#050608" : "#f6f7f9");
    } catch {
      /* ignore */
    }
    const btn = $("#theme-toggle");
    if (btn) {
      btn.innerHTML = state.theme === "dark" ? ICON_SUN_SVG : ICON_MOON_SVG;
      btn.title = state.theme === "dark" ? "Açık Tema" : "Koyu Tema";
    }
    if (state.items.length) {
      renderStockList(true);
    }
    if (state.view === "analyze" && state.activeCandles.length) {
      requestAnimationFrame(() => renderAnalyzeCharts());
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
      updateAnalyzeFavButton();
      if (!state.activeReport || state.activeReport.symbol !== state.activeSymbol) {
        loadAnalysis(state.activeSymbol, state.activeTf, false);
      } else {
        requestAnimationFrame(() => renderAnalyzeCharts());
        pollActiveAnalyzeQuote().catch(() => {});
      }
    } else if (valid === "portfolio") {
      loadPortfolio(true);
    } else if (valid === "tools") {
      renderSectors();
      loadAlerts();
      if (!state.settings) loadSettings();
      if (state.btLastEquity) requestAnimationFrame(() => redrawBacktestCharts());
    } else if (valid === "market" && state.liveEnabled) {
      pollMarketTicks().catch(() => {});
    }
    scheduleLivePolling();
    window.scrollTo({ top: 0, behavior: "instant" });
  }
  window.switchView = switchView;

  /* -------------------- Plain-Turkish Guidance Helpers -------------------- */

  function regimeGuideText(regime) {
    if (!regime) return "Borsa İstanbul verisi yükleniyor...";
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
    const minBuy = num(regime?.min_buy_score, 45);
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
      if (String(parsed.data.source || "").includes("demo")) return null;
      return parsed;
    } catch {
      return null;
    }
  }

  function writeMarketCache(data) {
    if (!data || String(data.source || "").includes("demo")) return;
    try {
      localStorage.setItem(CACHE_KEY, JSON.stringify({ ts: Date.now(), data }));
    } catch {
      /* ignore quota errors */
    }
  }

  const MACRO_DEFAULT_ITEMS = [
    { id: "xu100", label: "BIST 100", symbol: "XU100", unit: "pts" },
    { id: "usdtry", label: "USD/TRY", symbol: "USDTRY", unit: "₺" },
    { id: "sp500", label: "S&P 500", symbol: "SPX", unit: "pts" },
    { id: "vix", label: "VIX", symbol: "VIX", unit: "" },
    { id: "dxy", label: "DXY", symbol: "DXY", unit: "" },
    { id: "gold", label: "Altın", symbol: "XAU", unit: "$" },
    { id: "brent", label: "Brent", symbol: "BRENT", unit: "$" }
  ];

  function fmtMacroPrice(item) {
    const px = num(item?.price);
    if (px === null) return "—";
    const id = String(item?.id || "");
    if (id === "usdtry") return `₺${fmtNum(px, 2)}`;
    if (id === "gold" || id === "brent") return `$${fmtNum(px, px >= 100 ? 0 : 2)}`;
    if (id === "vix" || id === "dxy") return fmtNum(px, 2);
    return fmtNum(px, px >= 1000 ? 0 : 2);
  }

  function renderGlobalMacroStrip(macro) {
    if (!macro || typeof macro !== "object") return;
    state.macroData = macro;
    const byId = Object.assign({}, macro.by_id || {});
    const items = Array.isArray(macro.items) ? macro.items : [];
    for (const it of items) {
      if (it?.id) byId[it.id] = it;
    }

    for (const def of MACRO_DEFAULT_ITEMS) {
      const m = byId[def.id];
      const valEl = $(`#macro-${def.id}`);
      const chgEl = $(`#macro-${def.id}-chg`);
      if (valEl) valEl.textContent = fmtMacroPrice(m);
      if (chgEl) {
        const chg = num(m?.change_pct);
        chgEl.textContent = chg === null ? "—" : fmtPct(chg);
        const cls = def.id === "vix" ? (chg > 0 ? "neg" : chg < 0 ? "pos" : "flat") : chgClass(chg);
        chgEl.className = `macro-chg mono ${cls}`;
      }
    }

    const badge = $("#macro-risk-badge");
    const ra = macro.risk_appetite;
    if (badge && ra) {
      badge.textContent = ra.label_tr || "Dengeli";
      badge.className = `macro-risk-badge tone-${ra.tone || "caution"}`;
      badge.title = ra.summary_tr || "";
    }
  }

  async function fetchGlobalMacro(forceRefresh = false) {
    try {
      const data = await api(`/api/macro?refresh=${forceRefresh ? "true" : "false"}`, { timeoutMs: 12000 });
      if (data && (Array.isArray(data.items) || data.risk_appetite)) {
        renderGlobalMacroStrip(data);
      }
    } catch {
      /* keep last macro values */
    }
  }

  function _itemPe(it) {
    return num(it?.pe_ratio, num(it?.pe, num(it?.fundamentals?.pe_ratio)));
  }

  function _itemPb(it) {
    return num(it?.pb_ratio, num(it?.pb, num(it?.fundamentals?.pb_ratio)));
  }

  function _itemRoe(it) {
    return num(it?.roe_pct, num(it?.roe, num(it?.fundamentals?.roe_pct)));
  }

  function _itemDiv(it) {
    return num(it?.dividend_yield_pct, num(it?.dividend_yield, num(it?.fundamentals?.dividend_yield_pct)));
  }

  function _itemRvol(it) {
    return num(it?.rvol, num(it?.relative_volume, 1.0));
  }

  function applyInstitutionalPresetItems(baseItems, preset) {
    const src = Array.isArray(baseItems) ? baseItems.slice() : [];
    if (!preset || preset === "ALL") return src;

    if (preset === "smart_money") {
      let out = src.filter((it) => {
        const smAcc = Boolean(it?.smart_money?.is_accumulating || (num(it?.smart_money?.score, 0) >= 60));
        const rvol = _itemRvol(it);
        const chg = num(it?.change_pct, 0);
        const sc = num(it?.composite_score, 0);
        const rsi = num(it?.rsi, 50);
        return smAcc || (rvol >= 1.25 && chg > 0 && sc >= 20) || (sc >= 40 && rsi >= 48 && rsi <= 72 && chg >= 0.4);
      });
      if (!out.length) {
        out = src.filter((it) => num(it?.composite_score, 0) >= 25).slice(0, 30);
      }
      out.sort((a, b) => (_itemRvol(b) * 10 + num(b?.composite_score, 0)) - (_itemRvol(a) * 10 + num(a?.composite_score, 0)));
      return out;
    }

    if (preset === "low_risk_leaders") {
      let out = src.filter((it) => {
        const leader = Boolean(it?.is_bist30 || it?.is_bist100 || it?.submarket === "STARS");
        const sc = num(it?.composite_score, 0);
        const rsi = num(it?.rsi, 50);
        const vbts = Boolean(it?.vbts_risk || it?.safety_guard?.vbts_risk);
        const ill = Boolean(it?.inflation_illusion || it?.usd_analysis?.inflation_illusion);
        return leader && !vbts && !ill && sc >= 25 && rsi >= 38 && rsi <= 68;
      });
      if (!out.length) {
        out = src.filter((it) => Boolean(it?.is_bist30 || it?.is_bist100) && num(it?.composite_score, 0) >= 10).slice(0, 30);
      }
      out.sort((a, b) => num(b?.composite_score, 0) - num(a?.composite_score, 0));
      return out;
    }

    if (preset === "dividend_value") {
      let out = src.filter((it) => {
        const divY = _itemDiv(it);
        const pe = _itemPe(it);
        const pb = _itemPb(it);
        const roe = _itemRoe(it);
        const sc = num(it?.composite_score, 0);
        const hasDiv = divY !== null && divY >= 2.0;
        const cheapPe = pe !== null && pe > 0 && pe <= 14.0;
        const cheapPb = pb !== null && pb > 0 && pb <= 2.2;
        const highRoe = roe !== null && roe >= 18.0;
        return sc >= 0 && (hasDiv || (cheapPe && (cheapPb || highRoe)) || (cheapPb && highRoe));
      });
      if (!out.length) {
        out = src.filter((it) => Boolean(it?.is_bist100 || it?.is_bist30) && num(it?.composite_score, 0) >= 0).slice(0, 30);
      }
      out.sort((a, b) => {
        const scoreA = (num(_itemDiv(a), 0) * 5) + num(a?.composite_score, 0);
        const scoreB = (num(_itemDiv(b), 0) * 5) + num(b?.composite_score, 0);
        return scoreB - scoreA;
      });
      return out;
    }

    return src;
  }

  function updatePresetInfoBanner() {
    const info = $("#preset-active-info");
    const labels = {
      ALL: "",
      smart_money: "Akıllı Para: Yüksek göreli hacim ve kurumsal birikim ivmesi",
      low_risk_leaders: "Düşük Riskli Liderler: BIST 100/Yıldız Pazar, VBTS ve illüzyon filtresi aktif",
      dividend_value: "Temettü + Değer: Makul F/K, PD/DD, yüksek ROE ve temettü odağı"
    };
    if (info) {
      const txt = labels[state.activePreset] || "";
      info.textContent = txt ? `${txt} (${state.items.length} hisse)` : "";
      info.classList.toggle("hidden", !txt);
    }
    $$("[data-preset]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.preset === state.activePreset);
    });
  }

  function setInstitutionalPreset(preset) {
    state.activePreset = preset || "ALL";
    const base = state.allItems.length ? state.allItems : state.items.slice();
    state.items = applyInstitutionalPresetItems(base, state.activePreset);
    updateQuickCounts();
    updatePresetInfoBanner();
    applyFiltersAndRender(true);
  }

  function setTerminalViewMode(mode) {
    const valid = ["compact", "standard", "pro"].includes(mode) ? mode : "standard";
    state.terminalViewMode = valid;
    try {
      localStorage.setItem("bistq_vmode", valid);
    } catch {
      /* ignore */
    }
    const marketView = $("#view-market");
    if (marketView) marketView.setAttribute("data-terminal-view", valid);
    $$("[data-vmode]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.vmode === valid);
    });
  }

  function initMacroAndTerminalControls() {
    $$("[data-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        setInstitutionalPreset(btn.dataset.preset || "ALL");
      });
    });
    $$("[data-vmode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        setTerminalViewMode(btn.dataset.vmode || "standard");
      });
    });
    setTerminalViewMode(state.terminalViewMode);
    updatePresetInfoBanner();
    fetchGlobalMacro(false);
    setInterval(() => {
      if (state.liveEnabled && !document.hidden) fetchGlobalMacro(false);
    }, 30000);
  }

  setTimeout(() => initMacroAndTerminalControls(), 0);

  function hydrateMarketData(data) {
    state.marketData = data;
    state.allItems = Array.isArray(data?.items) ? data.items.slice() : [];
    state.items = applyInstitutionalPresetItems(state.allItems, state.activePreset);
    state.itemMap.clear();
    for (const it of state.allItems) {
      if (it?.symbol) state.itemMap.set(String(it.symbol).toUpperCase(), it);
    }

    const hdrCount = $("#hdr-count");
    if (hdrCount) hdrCount.textContent = `${state.allItems.length || data?.total_count || 0}`;

    updateLivePill(data);
    populateFilterDropdowns(data);
    renderMarketPulse(data);
    if (data?.global_macro) renderGlobalMacroStrip(data.global_macro);
    updatePresetInfoBanner();
    updateQuickCounts();
    applyFiltersAndRender(true);
    if (state.view === "tools") renderSectors();
    renderLOBDepthBar(data);
  }

  function renderLOBDepthBar(data) {
    const container = $("#m-lob-depth-bar");
    if (!container) return;
    const items = data?.items || [];
    const obi = items.length ? (num(items[0].obi_l5, 0)) : 0;
    const pct = 50 + (obi * 50);
    container.innerHTML = `
      <div class="lob-depth-track">
        <div class="lob-depth-fill" style="width:${pct}%"></div>
        <div class="lob-depth-label mono">Piyasa OBI: ${obi > 0 ? '+' : ''}${fmtNum(obi, 2)}</div>
      </div>
    `;
  }

  async function loadMarketData(forceRefresh = false, silent = false, attempt = 0) {
    if (state.isRefreshing) return;
    state.isRefreshing = true;
    const btnRef = $("#btn-refresh");
    if (btnRef) btnRef.disabled = true;

    try {
      const data = await api(`/api/screener/all?refresh=${forceRefresh ? "true" : "false"}`, { timeoutMs: 25000 });
      const incomingIsDemo = String(data?.source || "").includes("demo");
      const currentIsLive = Boolean(state.marketData && !String(state.marketData.source || "").includes("demo") && state.items.length > 0);
      if (incomingIsDemo && currentIsLive) {
        if (!silent) toast("Canlı veri geçici olarak yenilenemedi; mevcut canlı fiyatlar korundu.", "info");
        scheduleLivePolling();
        return;
      }
      if (!incomingIsDemo) writeMarketCache(data);
      hydrateMarketData(data);
      if (forceRefresh && !silent) {
        toast(incomingIsDemo ? "Canlı akış geçici olarak erişilemedi" : "Canlı BIST verileri güncellendi", incomingIsDemo ? "error" : "success");
      }
      scheduleLivePolling();
    } catch (err) {
      if (attempt < 1 && state.items.length === 0) {
        state.isRefreshing = false;
        if (btnRef) btnRef.disabled = false;
        if ($("#list-count-lbl")) $("#list-count-lbl").textContent = "Sunucu uyanıyor, yeniden deneniyor…";
        setTimeout(() => loadMarketData(false, silent, attempt + 1), 1800);
        return;
      }
      if (!silent) toast(`Veri alınamadı: ${err.message}`, "error");
      if (state.items.length === 0) {
        const box = $("#stock-list-container");
        if ($("#list-count-lbl")) $("#list-count-lbl").textContent = "Bağlantı hatası";
        if (box) {
          box.innerHTML = `
            <div class="empty-card">
              <div>Veriler yüklenemedi: ${esc(err.message)}</div>
              <button type="button" class="btn btn-primary" id="btn-retry-mkt">🔄 Tekrar Dene</button>
            </div>`;
          $("#btn-retry-mkt", box)?.addEventListener("click", () => {
            if ($("#list-count-lbl")) $("#list-count-lbl").textContent = "Yükleniyor…";
            loadMarketData(false, false, 0);
          });
        }
      }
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
    const regState = String(reg.state || "CAUTION").toUpperCase();
    document.documentElement.dataset.regime = regState;

    if ($("#m-xu")) $("#m-xu").textContent = xu !== null ? fmtNum(xu, 2) : "—";
    const elXuChg = $("#m-xu-chg");
    if (elXuChg) {
      elXuChg.textContent = xuChg !== null ? fmtPct(xuChg) : "—";
      elXuChg.className = `hero-chg-pill mono ${chgClass(xuChg)}`;
    }
    if ($("#m-fx")) $("#m-fx").textContent = fx !== null ? `₺${fmtNum(fx, 2)}` : "₺—";

    const elReg = $("#m-regime");
    if (elReg) {
      elReg.className = `regime-pill ${regState}`;
      elReg.textContent = reg.label_tr || regState;
    }
    if ($("#m-guide")) $("#m-guide").textContent = regimeGuideText(reg);

    const br = data?.full_breadth || {};
    const adv = num(br.advancing, 0);
    const flat = num(br.unchanged, 0);
    const dec = num(br.declining, 0);
    const tot = Math.max(1, num(br.total, adv + flat + dec));
    const advPct = Math.max(0, Math.min(100, Math.round((adv / tot) * 100)));

    const gaugeArc = $("#m-gauge-arc");
    const gaugeVal = $("#m-gauge-val");
    if (gaugeArc) {
      const circ = 251.3;
      gaugeArc.style.strokeDashoffset = String(+(circ * (1 - advPct / 100)).toFixed(1));
      gaugeArc.style.stroke = advPct >= 52 ? "var(--buy-vivid)" : advPct >= 38 ? "var(--hold)" : "var(--sell)";
    }
    if (gaugeVal) {
      gaugeVal.textContent = `${advPct}%`;
    }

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
      const ema50 = br.pct_above_ema50 !== undefined ? ` · EMA50+\u00a0%${fmtNum(br.pct_above_ema50, 0)}` : "";
      brTxt.textContent = `${adv}\u00a0Yükselen · ${flat}\u00a0Yatay · ${dec}\u00a0Düşen${ema50}`;
    }

    const cnt = data?.counts || {};
    const buyTot = num(cnt.STRONG_BUY, 0) + num(cnt.BUY, 0);
    const mrTot = num(cnt.MEAN_REVERSION, 0);
    const avgRsi = br.avg_rsi !== undefined ? ` · Ort.\u00a0RSI\u00a0${fmtNum(br.avg_rsi, 0)}` : "";
    if ($("#m-sigs")) $("#m-sigs").textContent = `${buyTot}\u00a0AL · ${mrTot}\u00a0Fırsat${avgRsi}`;
  }

  function populateFilterDropdowns(data) {
    const fMkt = $("#f-market");
    if (fMkt) {
      const prev = state.fMarket;
      const seen = new Map();
      for (const it of state.items) {
        const key = it.submarket || it.submarket_tr;
        if (key && !seen.has(key)) seen.set(key, it.submarket_tr || key);
      }
      const opts = [`<option value="ALL">Tüm Pazarlar (${state.items.length || 649})</option>`];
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

  function isVolumeSurge(it) {
    return num(it.rvol, 0) >= 1.8 && num(it.change_pct, 0) > 0.3 && num(it.turnover_try, 0) >= 2_500_000;
  }

  function updateQuickCounts() {
    let buy = 0;
    let mr = 0;
    let vol = 0;
    let div = 0;
    for (const it of state.items) {
      const s = String(it.signal || "").toUpperCase();
      if (s === "BUY" || s === "STRONG_BUY") buy++;
      if (it.mean_reversion?.triggered) mr++;
      if (isVolumeSurge(it)) vol++;
      if (it.dividend_star || num(it.dividend_yield_pct, 0) >= 3.0) div++;
    }
    if ($("#qc-all")) $("#qc-all").textContent = String(state.items.length);
    if ($("#qc-fav")) $("#qc-fav").textContent = String(state.favorites.size);
    if ($("#qc-buy")) $("#qc-buy").textContent = String(buy);
    if ($("#qc-vol")) $("#qc-vol").textContent = String(vol);
    if ($("#qc-mr")) $("#qc-mr").textContent = String(mr);
    if ($("#qc-div")) $("#qc-div").textContent = String(div);
  }

  function matchesFilters(it) {
    if (state.qf === "FAV") {
      if (!state.favorites.has(String(it.symbol || "").toUpperCase())) return false;
    } else if (state.qf === "BUY") {
      const s = String(it.signal || "").toUpperCase();
      if (s !== "BUY" && s !== "STRONG_BUY") return false;
    } else if (state.qf === "VOL") {
      if (!isVolumeSurge(it)) return false;
    } else if (state.qf === "MR") {
      if (!it.mean_reversion?.triggered) return false;
    } else if (state.qf === "DIV") {
      if (!(it.dividend_star || num(it.dividend_yield_pct, 0) >= 3.0)) return false;
    } else if (state.qf === "BIST30") {
      if (!it.is_bist30) return false;
    } else if (state.qf === "BIST100") {
      if (!it.is_bist100) return false;
    } else if (state.qf === "BYF") {
      const sub = `${it.submarket || ""} ${it.submarket_tr || ""} ${it.sector || ""}`.toLocaleUpperCase("tr-TR");
      if (!sub.includes("BYF") && !sub.includes("ETF") && !sub.includes("FON")) return false;
    } else if (state.qf === "SAFE") {
      if (it.safety_risk || it.submarket === "WL" || it.submarket === "PMTP") return false;
    }

    if (state.fMarket !== "ALL") {
      if (state.fMarket === "YIP_POIP") {
        if (it.submarket !== "WL" && it.submarket !== "PMTP") return false;
      } else if (it.submarket !== state.fMarket && it.submarket_tr !== state.fMarket) {
        return false;
      }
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
      if (mode === "rvol_desc") return (num(b.rvol, 0) - num(a.rvol, 0));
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

    if ($("#list-count-lbl")) $("#list-count-lbl").textContent = `${out.length} enstrüman listeleniyor`;
    if ($("#list-asof")) $("#list-asof").textContent = state.marketData?.as_of ? `Güncel: ${state.marketData.as_of}` : "";

    if (includeHighlights) renderHighlights();
    renderStockList(true);
  }

  function renderHighlights() {
    const wrap = $("#highlights-wrap");
    const strip = $("#hl-strip");
    if (!wrap || !strip) return;

    const cleanState = !state.search && state.fMarket === "ALL" && state.fSector === "ALL";
    if (!cleanState || state.items.length === 0) {
      setVisible(wrap, false);
      return;
    }

    let picks = [];
    if (state.hlTab === "VOL") {
      picks = state.items.filter(isVolumeSurge).sort((a, b) => num(b.rvol, 0) - num(a.rvol, 0)).slice(0, 10);
    } else if (state.hlTab === "MR") {
      picks = state.items
        .filter((x) => x.mean_reversion?.triggered)
        .sort((a, b) => num(b.mean_reversion?.score, 0) - num(a.mean_reversion?.score, 0))
        .slice(0, 10);
    } else if (state.hlTab === "FAV") {
      picks = state.items
        .filter((x) => state.favorites.has(String(x.symbol || "").toUpperCase()))
        .sort((a, b) => num(b.composite_score, 0) - num(a.composite_score, 0))
        .slice(0, 12);
    } else {
      picks = state.items
        .filter((x) => ["STRONG_BUY", "BUY"].includes(String(x.signal || "").toUpperCase()))
        .sort((a, b) => num(b.composite_score, 0) - num(a.composite_score, 0))
        .slice(0, 10);
    }

    setVisible(wrap, true);
    if (!picks.length) {
      const msg =
        state.hlTab === "FAV"
          ? "Favori listen boş. Hisselerin yanındaki ☆ yıldızına dokunarak takip listeni oluştur."
          : state.hlTab === "VOL"
            ? "Şu an yüksek hacim patlaması (RVOL ≥ 1.8x) tespit edilmedi."
            : "Bu kategoride şu an öne çıkan hisse bulunmuyor.";
      strip.innerHTML = `<div class="muted" style="font-size:12px;padding:6px 2px">${esc(msg)}</div>`;
      return;
    }

    strip.innerHTML = picks
      .map((it) => {
        const sc = sigClass(it.signal);
        const cc = chgClass(it.change_pct);
        const badgeExtra =
          state.hlTab === "VOL"
            ? `RVOL ${fmtNum(it.rvol, 1)}x`
            : state.hlTab === "MR"
              ? `Tepki ${fmtInt(it.mean_reversion?.score)}`
              : `${fmtInt(it.composite_score)}p`;
        const favBadge = state.hlTab === "FAV" ? favEntryBadgeHtml(it.symbol, it.price) : "";
        const spark = buildSparkSvg(it, 152, 40, "hl", "hl-spark");
        return `
          <button type="button" class="hl-card" data-sym="${esc(it.symbol)}">
            <div class="hl-top">
              <span class="hl-sym">${esc(it.symbol)}</span>
              <span class="sig-pill ${sc}">${esc(sigLabel(it))}</span>
            </div>
            <div class="hl-name">${esc(it.name || it.sector || "")}</div>
            ${spark}
            ${favBadge}
            <div class="hl-bot">
              <span class="hl-px">${esc(fmtPx(it.price, it.price_usd))}</span>
              <span class="hl-chg ${cc}">${esc(fmtPct(it.change_pct))}</span>
              <span class="hl-score">${esc(badgeExtra)}</span>
            </div>
          </button>`;
      })
      .join("");
  }

  function buildMobileRow(it) {
    const wrap = document.createElement("div");
    wrap.className = "m-row";
    wrap.dataset.sym = it.symbol;
    wrap.setAttribute("role", "button");
    wrap.tabIndex = 0;

    const sc = sigClass(it.signal);
    const cc = chgClass(it.change_pct);
    const avStyle = symAvatarStyle(it.symbol);
    const isFav = state.favorites.has(String(it.symbol || "").toUpperCase());
    const favBadge = isFav ? favEntryBadgeHtml(it.symbol, it.price) : "";
    const subTxt = it.name || it.sector || "";
    const spark = buildSparkSvg(it, 60, 28, "m");

    wrap.innerHTML = `
      <button type="button" class="fav-star ${isFav ? "active" : ""}" data-fav-sym="${esc(it.symbol)}" aria-label="Favori">${isFav ? "★" : "☆"}</button>
      <div class="sym-avatar" style="${avStyle}">${esc(symInitials(it.symbol))}</div>
      <div class="m-main">
        <div class="m-top">
          <span class="m-sym">${esc(it.symbol)}</span>
          <span class="sig-pill ${sc}">${esc(sigLabel(it))}</span>
        </div>
        <div class="m-sub">${esc(subTxt)}</div>
        ${favBadge}
      </div>
      <div class="m-spark-wrap">${spark}</div>
      <div class="m-right">
        <div class="m-px">${esc(fmtPx(it.price, it.price_usd))}</div>
        <div class="m-meta">
          <span class="m-chg ${cc}">${esc(fmtPct(it.change_pct))}</span>
          <span class="m-sc">${fmtInt(it.composite_score)}p</span>
        </div>
      </div>`;
    return wrap;
  }

  function buildDesktopRow(it) {
    const tr = document.createElement("tr");
    tr.dataset.sym = it.symbol;
    const sc = sigClass(it.signal);
    const cc = chgClass(it.change_pct);
    const avStyle = symAvatarStyle(it.symbol);
    const isFav = state.favorites.has(String(it.symbol || "").toUpperCase());
    const favBadge = isFav ? favEntryBadgeHtml(it.symbol, it.price) : "";
    const tp = it.trade_plan || {};
    const tpStr = tp.tp1_gain_pct ? `+${fmtNum(tp.tp1_gain_pct, 1)}%` : "—";
    const rsiStr = it.rsi !== undefined && it.rsi !== null ? fmtNum(it.rsi, 0) : "—";
    const spark = buildSparkSvg(it, 84, 28, "d");
    const scoreVal = num(it.composite_score, 0);
    const scorePct = Math.max(4, Math.min(100, Math.round(scoreVal)));
    const scoreCol = scoreVal >= 50 ? "var(--buy-vivid)" : scoreVal >= 25 ? "var(--primary)" : scoreVal >= 0 ? "var(--hold)" : "var(--sell)";

    tr.innerHTML = `
      <td>
        <div class="tbl-sym-cell">
          <button type="button" class="fav-star ${isFav ? "active" : ""}" data-fav-sym="${esc(it.symbol)}" aria-label="Favori">${isFav ? "★" : "☆"}</button>
          <span class="sym-avatar" style="${avStyle}">${esc(symInitials(it.symbol))}</span>
          <div>
            <div class="tbl-sym">${esc(it.symbol)}${it.is_bist30 ? ' <span class="tag-mini">B30</span>' : ""}</div>
            <div class="tbl-name">${esc(it.name || "")}</div>
            ${favBadge}
          </div>
        </div>
      </td>
      <td><div class="tbl-spark-cell">${spark}</div></td>
      <td class="num tbl-px">${esc(fmtPx(it.price, it.price_usd))}</td>
      <td class="num"><span class="tbl-chg tbl-chg-pill ${cc}">${esc(fmtPct(it.change_pct))}</span></td>
      <td><span class="sig-pill ${sc}">${esc(sigLabel(it))}</span></td>
      <td class="num">
        <div class="tbl-score-wrap">
          <div class="tbl-score-bar"><span style="width:${scorePct}%;background:${scoreCol}"></span></div>
          <strong class="tbl-sc">${fmtInt(it.composite_score)}</strong>
        </div>
      </td>
      <td class="num tbl-rsi">${esc(rsiStr)}</td>
      <td class="num">${esc(tpStr)}</td>
      <td class="muted">${esc(it.sector || it.submarket_tr || "—")}</td>`;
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
      const msg = state.qf === "FAV"
        ? "Takip listeniz henüz boş. Hisselerin yanındaki ☆ yıldızına dokunarak favori ekleyebilirsiniz."
        : "Eşleşen hisse bulunamadı.";
      box.innerHTML = `
        <div class="empty-card">
          <div>${esc(msg)}</div>
          <button type="button" class="btn btn-secondary" id="btn-empty-clear">Filtreleri Sıfırla</button>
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
            <div class="tbl-scroll">
              <table class="desktop-tbl">
                <thead>
                  <tr>
                    <th>Hisse</th>
                    <th>Trend</th>
                    <th class="num">Fiyat</th>
                    <th class="num">Değişim</th>
                    <th>Sinyal</th>
                    <th class="num">Skor</th>
                    <th class="num">RSI</th>
                    <th class="num">TP1</th>
                    <th>Sektör</th>
                  </tr>
                </thead>
                <tbody></tbody>
              </table>
            </div>`;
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
    updateAnalyzeFavButton();

    if (state.view !== "analyze") {
      switchView("analyze");
    } else {
      loadAnalysis(clean, state.activeTf, false);
    }
  }

  function updateAnalyzeScoreRing(rawScore) {
    const score = num(rawScore, 0);
    const clamped = Math.max(0, Math.min(100, Math.round(score)));
    const arc = $("#an-sring-arc");
    const valEl = $("#an-score-big");
    if (arc) {
      const circ = 182.2;
      arc.style.strokeDashoffset = String(+(circ * (1 - clamped / 100)).toFixed(1));
      arc.style.stroke = score >= 50 ? "var(--buy-vivid)" : score >= 25 ? "var(--primary)" : score >= 0 ? "var(--hold)" : "var(--sell)";
    }
    if (valEl) {
      valEl.textContent = fmtInt(score);
    }
  }

  function renderInstantStockPreview(previewItem) {
    if (!previewItem) return;
    const clean = String(previewItem.symbol || state.activeSymbol || "").toUpperCase();
    if ($("#an-title")) $("#an-title").textContent = previewItem.name ? `${clean} — ${previewItem.name}` : clean;
    const sigEl = $("#an-sig");
    if (sigEl) {
      sigEl.className = `sig-badge sig-pill ${sigClass(previewItem.signal)}`;
      sigEl.textContent = sigLabel(previewItem);
    }
    const subEl = $("#an-sub");
    if (subEl) {
      const parts = [
        previewItem.sector,
        previewItem.submarket_tr || previewItem.submarket,
        previewItem.rsi !== undefined && previewItem.rsi !== null ? `RSI ${fmtNum(previewItem.rsi, 1)}` : "",
        "Grafik & ML yükleniyor…"
      ].filter(Boolean);
      subEl.textContent = parts.join(" · ");
    }
    if ($("#an-px")) $("#an-px").textContent = fmtPx(previewItem.price, previewItem.price_usd);
    const chgEl = $("#an-chg");
    if (chgEl) {
      chgEl.textContent = fmtPct(previewItem.change_pct);
      chgEl.className = `mono an-chg-pill ${chgClass(previewItem.change_pct)}`;
    }
    updateAnalyzeScoreRing(previewItem.composite_score);
    const verdict = verdictText(previewItem, state.marketData?.regime);
    const vBox = $("#an-verdict");
    if (vBox) {
      vBox.className = `verdict-box verdict-${verdict.tone}`;
      vBox.innerHTML = `
        <div class="verdict-head">${esc(verdict.head)}</div>
        <div class="verdict-body">${esc(verdict.body)}</div>`;
    }
    if ($("#tv-ohlc-bar")) $("#tv-ohlc-bar").textContent = "Mum verileri ve AI/ML analiz hazırlanıyor…";
    renderPlanAndSizing(previewItem, state.marketData?.regime);
    updateAnalyzeFavButton();
  }

  async function loadAnalysis(sym, tf = "1d", forceFresh = false) {
    const clean = String(sym || "THYAO").trim().toUpperCase().replace(/\.IS$/i, "");
    state.activeSymbol = clean;
    state.activeTf = tf;

    const inp = $("#an-sym-input");
    if (inp) inp.value = clean;
    $$(".an-tf").forEach((b) => b.classList.toggle("active", b.dataset.tf === tf));
    updateAnalyzeFavButton();

    const key = `${clean}|${tf}`;
    const ttlMs = state.marketOpen ? CACHE_TTL_OPEN_MS : CACHE_TTL_CLOSED_MS;
    const cached = state.analyzeCache.get(key);
    if (!forceFresh && cached && Date.now() - cached.ts < ttlMs) {
      renderAnalyzeReport(
        cached.data.report,
        cached.data.regime,
        cached.data.candles,
        cached.data.markers || [],
        cached.data.xu100_rel || []
      );
      return;
    }

    const previewItem = state.itemMap.get(clean);
    if (previewItem) {
      renderInstantStockPreview(previewItem);
    } else {
      if ($("#an-title")) $("#an-title").textContent = `${clean} Yükleniyor…`;
      const vBox = $("#an-verdict");
      if (vBox) vBox.innerHTML = `<div class="verdict-head">Canlı teknik &amp; temel analiz yükleniyor…</div>`;
    }

    try {
      const data = await api(
        `/api/analyze/${encodeURIComponent(clean)}?timeframe=${encodeURIComponent(tf)}&refresh=${forceFresh ? "true" : "false"}`,
        { timeoutMs: 22000 }
      );
      if (!data?.report) throw new Error("Analiz raporu boş döndü");
      state.analyzeCache.set(key, { ts: Date.now(), data });
      if (state.activeSymbol === clean && state.activeTf === tf) {
        updateLivePill(data);
        renderAnalyzeReport(
          data.report,
          data.regime || state.marketData?.regime,
          data.candles || [],
          data.markers || [],
          data.xu100_rel || []
        );
      }
    } catch (err) {
      const vBox = $("#an-verdict");
      if (vBox && !previewItem) {
        vBox.innerHTML = `<div class="verdict-head">Analiz alınamadı</div><div class="verdict-body">${esc(err.message)}</div>`;
      } else if (previewItem && $("#an-sub")) {
        const fallbackParts = [
          previewItem.sector,
          previewItem.submarket_tr || previewItem.submarket,
          previewItem.rsi !== undefined && previewItem.rsi !== null ? `RSI ${fmtNum(previewItem.rsi, 1)}` : "",
          "Özet görünüm"
        ].filter(Boolean);
        $("#an-sub").textContent = fallbackParts.join(" · ");
      }
      if ($("#tv-ohlc-bar")) {
        $("#tv-ohlc-bar").textContent = `Grafik verisi geçici olarak alınamadı`;
      }
      if (!state.activeCandles.length) {
        setVisible($("#tv-chart-box"), false);
        setVisible($("#canvas-fallback-wrap"), false);
      }
      toast(`Analiz hatası: ${err.message}`, "error");
    }
  }

  function computePositionSizing(report, regime) {
    const tp = report?.trade_plan || {};
    const entry = num(tp.entry_price, num(report?.price, 0));
    const stop = num(tp.stop_loss, entry > 0 ? entry * 0.96 : 0);
    const cap = num(state.selectedCap, 250000);
    const riskPct = num(state.settings?.risk_per_trade_pct, 1.5) / 100;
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
    if ($("#an-lot-meta")) {
      $("#an-lot-meta").textContent = `${fmtMoney(sz.cap)} sermaye: ${fmtInt(sz.shares)} Lot (${fmtMoney(sz.posVal)} · Risk: ${fmtMoney(sz.totalRisk)})`;
    }

    $$("#cap-pills .cap-pill").forEach((b) => {
      b.classList.toggle("active", Number(b.dataset.cap) === state.selectedCap);
    });

    const usdRate = num(state.marketData?.usdtry_rate, 0);
    const pxStr = (v) => (v > 0 ? fmtPx(v, usdRate > 0 ? v / usdRate : null) : "—");

    const rail = $("#an-plan-rail");
    if (rail && sz.entry > 0 && sz.stop > 0 && sz.tp2 > sz.stop) {
      const span = Math.max(0.0001, sz.tp2 - sz.stop);
      const riskW = Math.max(8, Math.min(55, ((sz.entry - sz.stop) / span) * 100));
      const rewardW = 100 - riskW;
      const rr = sz.stopPct > 0.01 ? (sz.tp1Pct / Math.abs(sz.stopPct)) : 0;
      setVisible(rail, true);
      rail.innerHTML = `
        <div class="rail-labels">
          <div class="rail-pt"><small>STOP</small><strong class="neg">${esc(pxStr(sz.stop))}</strong></div>
          <div class="rail-pt"><small>GİRİŞ</small><strong>${esc(pxStr(sz.entry))}</strong></div>
          <div class="rail-pt"><small>TP2</small><strong class="pos">${esc(pxStr(sz.tp2))}</strong></div>
        </div>
        <div class="rail-track">
          <div class="rail-risk" style="width:${riskW.toFixed(1)}%"></div>
          <div class="rail-reward" style="width:${rewardW.toFixed(1)}%"></div>
          <div class="rail-marker" style="left:${riskW.toFixed(1)}%"></div>
        </div>
        <div class="rail-foot mono">
          <span>Risk -${fmtNum(Math.abs(sz.stopPct), 1)}%</span>
          <span>${rr > 0 ? `R:R ${fmtNum(rr, 2)}x` : ""}</span>
          <span>Potansiyel +${fmtNum(sz.tp2Pct, 1)}%</span>
        </div>`;
    } else if (rail) {
      setVisible(rail, false);
    }

    const grid = $("#an-plan-grid");
    if (grid) {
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

  function renderAnalyzeReport(r, regime, candles, markers = null, xu100Rel = null) {
    state.activeReport = r;
    state.activeRegime = regime;
    state.activeCandles = candles || [];
    if (Array.isArray(markers)) state.activeMarkers = markers;
    if (Array.isArray(xu100Rel)) state.activeXuRel = xu100Rel;

    const patStrip = $("#an-pattern-strip");
    if (patStrip) {
      const rec = (state.activeMarkers || []).slice(-4).reverse();
      if (rec.length) {
        setVisible(patStrip, true);
        patStrip.innerHTML = rec
          .map((m) => `<span class="pat-pill" style="border-color:${esc(m.color || "var(--border)")}">${esc(m.label_tr || m.text)} · <span class="mono muted">${esc(String(m.date || "").slice(5, 10))}</span></span>`)
          .join("");
      } else {
        setVisible(patStrip, false);
      }
    }

    if ($("#an-title")) $("#an-title").textContent = r.name ? `${r.symbol} — ${r.name}` : r.symbol;
    const sigEl = $("#an-sig");
    if (sigEl) {
      sigEl.className = `sig-badge sig-pill ${sigClass(r.signal)}`;
      sigEl.textContent = sigLabel(r);
    }

    const subEl = $("#an-sub");
    if (subEl) {
      const srcTag = String(r.source || "").includes("bist_live")
        ? "Canlı BIST"
        : String(r.source || "").includes("demo")
          ? "Demo"
          : (r.source || "");
      const parts = [
        r.sector,
        r.submarket_tr || r.submarket,
        r.confidence !== undefined ? `Güven %${fmtNum(r.confidence, 0)}` : "",
        r.indicators?.rsi !== undefined ? `RSI ${fmtNum(r.indicators.rsi, 1)}` : (r.rsi !== undefined ? `RSI ${fmtNum(r.rsi, 1)}` : ""),
        srcTag
      ].filter(Boolean);
      subEl.textContent = parts.join(" · ");
    }

    if ($("#an-px")) $("#an-px").textContent = fmtPx(r.price, r.price_usd);
    const chgEl = $("#an-chg");
    if (chgEl) {
      chgEl.textContent = fmtPct(r.change_pct);
      chgEl.className = `mono an-chg-pill ${chgClass(r.change_pct)}`;
    }
    const listItem = state.itemMap.get(String(r.symbol || "").toUpperCase());
    if (listItem && !String(r.source || "").includes("demo") && num(r.price) > 0) {
      const prevListPx = num(listItem.price, r.price);
      listItem.price = r.price;
      if (num(r.change_pct) !== null) listItem.change_pct = r.change_pct;
      if (num(state.marketData?.usdtry_rate) > 0) {
        listItem.price_usd = Number((r.price / state.marketData.usdtry_rate).toFixed(3));
      }
      patchVisibleSymbolRow(listItem.symbol, listItem, r.price - prevListPx);
    }
    updateAnalyzeFavButton();
    if ($("#an-al-price") && r.price) {
      $("#an-al-price").placeholder = `Örn: ${(r.price * 1.03).toFixed(2)}`;
    }

    const verdict = verdictText(r, regime);
    const vBox = $("#an-verdict");
    if (vBox) {
      vBox.className = `verdict-box verdict-${verdict.tone}`;
      vBox.innerHTML = `
        <div class="verdict-head">${esc(verdict.head)}</div>
        <div class="verdict-body">${esc(verdict.body)}</div>`;
    }

    const aiOut = $("#an-ai-out");
    if (aiOut && aiOut.dataset.sym !== r.symbol) {
      aiOut.dataset.sym = r.symbol;
      aiOut.className = "muted ai-placeholder";
      aiOut.innerHTML = `${esc(r.symbol)} için teknik, temel, dolar bazlı görünüm ve güncel KAP özetini görmek için <strong>AI Yorumla</strong> butonuna dokunun.`;
    }

    renderPlanAndSizing(r, regime);

    const srBox = $("#an-sr-strip");
    if (srBox) {
      const sr = r.support_resistance || {};
      const sup = Array.isArray(sr.supports) ? sr.supports.slice(0, 2) : (sr.nearest_support ? [sr.nearest_support] : []);
      const res = Array.isArray(sr.resistances) ? sr.resistances.slice(0, 2) : (sr.nearest_resistance ? [sr.nearest_resistance] : []);
      const supTxt = sup.length ? sup.map((x) => fmtPx(num(x?.price ?? x))).join(" / ") : "—";
      const resTxt = res.length ? res.map((x) => fmtPx(num(x?.price ?? x))).join(" / ") : "—";
      setVisible(srBox, true);
      srBox.innerHTML = `
        <span><strong>Destekler:</strong> ${esc(supTxt)}</span>
        <span><strong>Dirençler:</strong> ${esc(resTxt)}</span>`;
    }

    updateAnalyzeScoreRing(r.composite_score);

    const pilBox = $("#an-pillars");
    if (pilBox) {
      const pil = r.pillars || {};
      const labels = {
        trend: "Trend Gücü",
        momentum: "Momentum",
        volume: "Hacim Akışı",
        structure: "Fiyat Yapısı",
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
              const raw = num(v, 0);
              const val = Math.max(0, Math.min(100, (raw + 100) / 2));
              const fillCls = raw > 10 ? "is-pos" : raw < -10 ? "is-neg" : "";
              const numCls = raw > 10 ? "pos" : raw < -10 ? "neg" : "";
              return `
                <div class="pillar-row">
                  <span class="pil-lbl">${esc(labels[k] || k)}</span>
                  <div class="pil-track"><div class="pil-fill ${fillCls}" style="width:${val}%"></div></div>
                  <span class="pil-num ${numCls}">${raw > 0 ? `+${Math.round(raw)}` : Math.round(raw)}</span>
                </div>`;
            })
            .join("")
        : `<div class="muted">Puan alt kırılımı bulunmuyor.</div>`;
    }

    const rsnEl = $("#an-reasons");
    if (rsnEl) {
      const list = Array.isArray(r.reasons) ? r.reasons : [];
      rsnEl.innerHTML = list.length
        ? list.map((x) => `<li>${esc(x)}</li>`).join("")
        : `<li class="muted">Öne çıkan ek gerekçe yok.</li>`;
    }

    const wrnEl = $("#an-warnings");
    if (wrnEl) {
      const list = Array.isArray(r.warnings) ? r.warnings : [];
      wrnEl.innerHTML = list.length
        ? list.map((x) => `<li>${esc(x)}</li>`).join("")
        : `<li class="muted">Kritik uyarı bulunmuyor.</li>`;
    }

    renderIntelCards(r);
    renderKapList(r);
    updateAnalyzeFavButton();

    requestAnimationFrame(() => renderAnalyzeCharts());
  }

  function renderIntelCards(r) {
    const grid = $("#an-intel-grid");
    if (!grid) return;

    const fund = r.fundamentals || {};
    const usd = r.usd_analysis || {};
    const safe = r.safety_guard || {};
    const ml = r.ml_meta || {};
    const mtf = r.mtf_confirmation || {};

    const pe = fund.pe_ratio ?? fund.pe ?? fund.fk;
    const pb = fund.pb_ratio ?? fund.pb ?? fund.pddd;
    const roe = fund.roe_pct ?? fund.roe;
    const divY = fund.dividend_yield_pct ?? state.itemMap.get(r.symbol)?.dividend_yield_pct;
    const earnDt = r.next_earnings_date ?? state.itemMap.get(r.symbol)?.next_earnings_date;
    const earnDays = r.days_to_earnings ?? state.itemMap.get(r.symbol)?.days_to_earnings;
    const newsPts = num(r.kap_catalysts?.news_impact_pts);
    const fundGrade = r.fund_grade || fund.grade || "—";

    const usdPx = usd.price_usd ?? usd.usd_price ?? r.price_usd;
    const usdChg = usd.change_60d_usd_pct ?? usd.change_20d_usd_pct;
    const xuRel = r.indicators?.rs_20;

    const riskLvl = safe.passed === false ? (safe.vbts_risk ? "Yüksek (VBTS)" : "Dikkat") : (r.safety_risk || "Düşük");
    const safeNote = (Array.isArray(safe.flags) && safe.flags.length ? safe.flags.join(", ") : safe.reason || safe.note) || "Likidite ve oynaklık normal sınırda.";

    const mlProb = ml.win_probability_pct ?? ml.prob_up ?? ml.probability;
    const mtfTxt = mtf.timeframe ? `4S Skor: ${mtf.score > 0 ? `+${mtf.score}` : mtf.score} (${mtf.aligned ? "Uyumlu" : "Karışık"})` : "Standart 1G";

    const fundSubParts = [
      roe !== undefined && roe !== null ? `ROE %${fmtNum(roe, 1)}` : "",
      divY !== undefined && divY !== null && Number(divY) > 0 ? `Temettü %${fmtNum(divY, 1)}` : "",
      earnDt ? `Bilanço ${earnDt}${earnDays !== null && earnDays !== undefined ? ` (${earnDays}g)` : ""}` : "",
      newsPts !== null && Math.abs(newsPts) >= 1 ? `Haber ${newsPts > 0 ? `+${newsPts}` : newsPts}p` : ""
    ].filter(Boolean);

    grid.innerHTML = `
      <div class="intel-card">
        <div class="intel-title">Temel, Temettü &amp; Bilanço (Not: ${esc(fundGrade)})</div>
        <div class="intel-row"><span>F/K: <strong>${pe !== undefined && pe !== null ? fmtNum(pe, 1) : "—"}</strong></span><span>PD/DD: <strong>${pb !== undefined && pb !== null ? fmtNum(pb, 2) : "—"}</strong></span></div>
        <div class="intel-sub">${fundSubParts.length ? esc(fundSubParts.join(" · ")) : esc(fund.summary_tr || fund.summary || "Bilanço rasyoları dengeli.")}</div>
      </div>
      <div class="intel-card">
        <div class="intel-title">Dolar &amp; Endeks Kıyas</div>
        <div class="intel-row"><span>USD Fiyat: <strong>${usdPx ? `$${fmtNum(usdPx, 2)}` : "—"}</strong></span><span>${usdChg !== undefined && usdChg !== null ? `60G USD: ${fmtPct(usdChg)}` : ""}</span></div>
        <div class="intel-sub">${usd.summary_tr ? esc(usd.summary_tr) : xuRel !== undefined ? `20G XU100 Göreli Güç: ${fmtPct(xuRel)}` : "Döviz bazlı değerleme normal."}</div>
      </div>
      <div class="intel-card">
        <div class="intel-title">Güvenlik Kalkanı (${esc(riskLvl)})</div>
        <div class="intel-sub">${esc(safeNote)}</div>
      </div>
      <div class="intel-card">
        <div class="intel-title">Yapay Zekâ &amp; Çoklu Zaman</div>
        <div class="intel-row"><span>ML Olasılık: <strong>${mlProb !== undefined && mlProb !== null ? `%${fmtNum(num(mlProb) <= 1 ? mlProb * 100 : mlProb, 0)}` : "—"}</strong></span></div>
        <div class="intel-sub">${esc(mtfTxt)}</div>
      </div>`;
  }

  function renderKapList(r) {
    const box = $("#an-kap");
    if (!box) return;
    const kapObj = r.kap_catalysts;
    const items = Array.isArray(kapObj)
      ? kapObj
      : Array.isArray(kapObj?.headlines)
        ? kapObj.headlines
        : Array.isArray(kapObj?.items)
          ? kapObj.items
          : Array.isArray(kapObj?.disclosures)
            ? kapObj.disclosures
            : [];
    if (!items.length) {
      box.innerHTML = `<div class="muted">Yakın tarihli öne çıkan KAP bildirimi bulunamadı.</div>`;
      return;
    }
    box.innerHTML = items
      .slice(0, 6)
      .map((k) => {
        const title = typeof k === "string" ? k : (k.title || k.headline || k.summary || "KAP Bildirimi");
        const dt = typeof k === "object" && (k.published || k.date || k.published_at) ? `<span>${esc(k.published || k.date || k.published_at)}</span>` : "";
        return `<div class="kap-item"><strong>${esc(title)}</strong>${dt}</div>`;
      })
      .join("");
  }

  /* -------------------- TradingView Lightweight Charts (v4.0) + Canvas Fallback -------------------- */

  function candleTimeKey(dateStr, isIntraday) {
    const raw = String(dateStr || "").trim();
    if (!raw) return null;
    if (!isIntraday) {
      return raw.slice(0, 10);
    }
    const iso = raw.includes("T") ? raw : raw.replace(" ", "T");
    const ms = Date.parse(iso + "Z");
    if (!Number.isFinite(ms)) return null;
    return Math.floor(ms / 1000);
  }

  function tvThemeOptions() {
    const isDark = state.theme === "dark";
    return {
      layout: {
        background: { type: "solid", color: isDark ? "#0e1117" : "#ffffff" },
        textColor: isDark ? "#788498" : "#6c788e",
        fontFamily: "Plus Jakarta Sans, system-ui, sans-serif",
        fontSize: 11
      },
      grid: {
        vertLines: { color: isDark ? "rgba(255,255,255,0.045)" : "rgba(15,23,42,0.05)" },
        horzLines: { color: isDark ? "rgba(255,255,255,0.045)" : "rgba(15,23,42,0.05)" }
      },
      rightPriceScale: {
        borderColor: isDark ? "rgba(255,255,255,0.08)" : "rgba(15,23,42,0.09)",
        scaleMargins: { top: 0.08, bottom: 0.24 }
      },
      timeScale: {
        borderColor: isDark ? "rgba(255,255,255,0.08)" : "rgba(15,23,42,0.09)",
        timeVisible: state.activeTf === "4h",
        secondsVisible: false
      },
      crosshair: { mode: 0 }
    };
  }

  function ensureTvChart() {
    const box = $("#tv-chart-box");
    const lwc = window.LightweightCharts;
    if (!box || !lwc || typeof lwc.createChart !== "function") return false;

    if (!state.tv.chart) {
      const h = box.clientHeight || (state.isDesktop ? 375 : 310);
      const chart = lwc.createChart(box, {
        width: box.clientWidth || 320,
        height: h,
        handleScroll: { mouseWheel: true, pressedMouseMove: true, horzTouchDrag: true, vertTouchDrag: false },
        handleScale: { axisPressedMouseMove: true, mouseWheel: true, pinch: true },
        ...tvThemeOptions()
      });

      const candles = chart.addCandlestickSeries({
        upColor: "#10b981",
        downColor: "#ef4444",
        borderUpColor: "#10b981",
        borderDownColor: "#ef4444",
        wickUpColor: "#10b981",
        wickDownColor: "#ef4444"
      });
      const volume = chart.addHistogramSeries({
        priceFormat: { type: "volume" },
        priceScaleId: ""
      });
      volume.priceScale().applyOptions({ scaleMargins: { top: 0.8, bottom: 0 } });

      const ema21 = chart.addLineSeries({ color: "#58a6ff", lineWidth: 1.5, priceLineVisible: false, lastValueVisible: false });
      const ema50 = chart.addLineSeries({ color: "#f59e0b", lineWidth: 1.5, priceLineVisible: false, lastValueVisible: false });
      const supertrend = chart.addLineSeries({ color: "#06b6d4", lineWidth: 1.5, lineStyle: 2, priceLineVisible: false, lastValueVisible: false });
      const rsLine = chart.addLineSeries({
        priceScaleId: "left",
        color: "#fbbf24",
        lineWidth: 1.6,
        lineStyle: 0,
        priceLineVisible: false,
        lastValueVisible: true,
        title: "vs XU100"
      });
      chart.applyOptions({ leftPriceScale: { visible: false, borderColor: "rgba(148,163,184,0.18)" } });

      chart.subscribeCrosshairMove((param) => {
        const barEl = $("#tv-ohlc-bar");
        if (!barEl) return;
        const d = param?.seriesData?.get(candles);
        if (!d || d.close === undefined) {
          barEl.textContent = "Yakınlaştır · Sürükle · Dokun";
          return;
        }
        const v = param?.seriesData?.get(volume);
        const volStr = v && v.value ? ` · Hacim ${fmtInt(v.value)}` : "";
        barEl.textContent = `Aç ${fmtNum(d.open)} · Yük ${fmtNum(d.high)} · Düş ${fmtNum(d.low)} · Kap ${fmtNum(d.close)}${volStr}`;
      });

      if (typeof ResizeObserver !== "undefined") {
        const ro = new ResizeObserver((entries) => {
          for (const ent of entries) {
            const w = Math.floor(ent.contentRect.width);
            const ch = Math.floor(ent.contentRect.height) || (state.isDesktop ? 360 : 300);
            if (w > 40) chart.applyOptions({ width: w, height: ch });
          }
        });
        ro.observe(box);
        state.tv.ro = ro;
      }

      state.tv.chart = chart;
      state.tv.candles = candles;
      state.tv.volume = volume;
      state.tv.ema21 = ema21;
      state.tv.ema50 = ema50;
      state.tv.supertrend = supertrend;
      state.tv.rsLine = rsLine;
    } else {
      state.tv.chart.applyOptions(tvThemeOptions());
    }
    return true;
  }

  function applyTvPriceLines() {
    if (!state.tv.candles) return;
    for (const pl of state.tv.priceLines) {
      try {
        state.tv.candles.removePriceLine(pl);
      } catch {
        /* ignore */
      }
    }
    state.tv.priceLines = [];

    if (!state.tvOverlays.plan) return;
    const tp = state.activeReport?.trade_plan || {};
    const addLine = (price, color, title) => {
      const p = num(price);
      if (!p || p <= 0) return;
      const line = state.tv.candles.createPriceLine({
        price: p,
        color,
        lineWidth: 1,
        lineStyle: 2,
        axisLabelVisible: true,
        title
      });
      state.tv.priceLines.push(line);
    };
    addLine(tp.stop_loss, "#f43f5e", "STOP");
    addLine(tp.take_profit_1, "#10b981", "H1");
    addLine(tp.take_profit_2, "#14b8a6", "H2");
  }

  function renderAnalyzeCharts() {
    const candles = state.activeCandles;
    if (!candles || !candles.length) return;

    const hasTv = ensureTvChart();
    setVisible($("#tv-chart-box"), hasTv);
    setVisible($("#canvas-fallback-wrap"), !hasTv);

    if (hasTv) {
      const isIntraday = state.activeTf === "4h";
      const byTime = new Map();
      for (const c of candles) {
        const t = candleTimeKey(c.date, isIntraday);
        const cl = num(c.close);
        if (t === null || cl === null) continue;
        byTime.set(t, {
          time: t,
          open: num(c.open, cl),
          high: num(c.high, cl),
          low: num(c.low, cl),
          close: cl,
          volume: num(c.volume, 0),
          ema21: num(c.ema21),
          ema50: num(c.ema50),
          supertrend: num(c.supertrend)
        });
      }
      const sorted = Array.from(byTime.values()).sort((a, b) => (a.time < b.time ? -1 : a.time > b.time ? 1 : 0));

      state.tv.candles.setData(sorted.map((x) => ({ time: x.time, open: x.open, high: x.high, low: x.low, close: x.close })));
      state.tv.volume.setData(
        state.tvOverlays.vol
          ? sorted.map((x) => ({
              time: x.time,
              value: x.volume,
              color: x.close >= x.open ? "rgba(16,185,129,0.34)" : "rgba(244,63,94,0.34)"
            }))
          : []
      );
      state.tv.ema21.setData(
        state.tvOverlays.ema ? sorted.filter((x) => x.ema21 > 0).map((x) => ({ time: x.time, value: x.ema21 })) : []
      );
      state.tv.ema50.setData(
        state.tvOverlays.ema ? sorted.filter((x) => x.ema50 > 0).map((x) => ({ time: x.time, value: x.ema50 })) : []
      );
      state.tv.supertrend.setData(
        state.tvOverlays.st ? sorted.filter((x) => x.supertrend > 0).map((x) => ({ time: x.time, value: x.supertrend })) : []
      );

      // v6.0 Automatic Chart Pattern, Divergence & Signal Markers
      if (typeof state.tv.candles.setMarkers === "function") {
        if (state.tvOverlays.markers && Array.isArray(state.activeMarkers) && state.activeMarkers.length) {
          const tvMarkers = [];
          for (const mk of state.activeMarkers) {
            const mt = candleTimeKey(mk.date, isIntraday);
            if (mt === null || !byTime.has(mt)) continue;
            tvMarkers.push({
              time: mt,
              position: mk.position || "belowBar",
              color: mk.color || "#10b981",
              shape: mk.shape || "arrowUp",
              text: mk.text || ""
            });
          }
          tvMarkers.sort((a, b) => (a.time < b.time ? -1 : a.time > b.time ? 1 : 0));
          state.tv.candles.setMarkers(tvMarkers);
        } else {
          state.tv.candles.setMarkers([]);
        }
      }

      // v6.0 Relative Strength vs XU100 overlay
      if (state.tv.rsLine) {
        const showRs = Boolean(state.tvOverlays.rs && Array.isArray(state.activeXuRel) && state.activeXuRel.length);
        state.tv.chart.applyOptions({ leftPriceScale: { visible: showRs } });
        if (showRs) {
          const rsMap = new Map();
          for (const pt of state.activeXuRel) {
            const rt = candleTimeKey(pt.date, isIntraday);
            const rv = num(pt.value);
            if (rt !== null && rv !== null) rsMap.set(rt, { time: rt, value: rv });
          }
          const rsSorted = Array.from(rsMap.values()).sort((a, b) => (a.time < b.time ? -1 : a.time > b.time ? 1 : 0));
          state.tv.rsLine.setData(rsSorted);
        } else {
          state.tv.rsLine.setData([]);
        }
      }

      state.tv.lastBarTime = sorted.length ? sorted[sorted.length - 1].time : null;
      applyTvPriceLines();
      state.tv.chart.timeScale().fitContent();
    } else {
      drawFallbackCanvasPrice();
    }

    drawRsiMiniChart();
  }

  function updateLiveLastCandle(last) {
    if (state.tv.candles && state.tv.lastBarTime !== null) {
      const cl = num(last.close);
      if (cl !== null) {
        try {
          state.tv.candles.update({
            time: state.tv.lastBarTime,
            open: num(last.open, cl),
            high: num(last.high, cl),
            low: num(last.low, cl),
            close: cl
          });
          if (state.tvOverlays.vol && state.tv.volume && num(last.volume) > 0) {
            state.tv.volume.update({
              time: state.tv.lastBarTime,
              value: num(last.volume),
              color: cl >= num(last.open, cl) ? "rgba(16,185,129,0.34)" : "rgba(244,63,94,0.34)"
            });
          }
        } catch {
          renderAnalyzeCharts();
        }
      }
      drawRsiMiniChart();
    } else {
      requestAnimationFrame(() => renderAnalyzeCharts());
    }
  }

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

  function drawRsiMiniChart() {
    const rCanvas = $("#rsi-chart");
    const candles = state.activeCandles;
    if (!rCanvas || !candles || !candles.length) return;
    const data = candles.slice(-90);
    const rGeom = prepCanvas(rCanvas, 70);
    if (!rGeom) return;

    const { ctx: rCtx, w: rw, h: rh } = rGeom;
    const isDark = state.theme === "dark";
    const gridCol = isDark ? "rgba(148,163,184,0.16)" : "rgba(15,23,42,0.1)";
    const txtCol = isDark ? "#94a3b8" : "#64748b";
    rCtx.clearRect(0, 0, rw, rh);

    const rPad = { l: 8, r: 44, t: 8, b: 8 };
    const rph = rh - rPad.t - rPad.b;
    const step = (rw - rPad.l - rPad.r) / Math.max(1, data.length);
    const ry = (v) => rPad.t + ((100 - v) / 100) * rph;

    rCtx.strokeStyle = gridCol;
    rCtx.font = "10px JetBrains Mono, monospace";
    rCtx.fillStyle = txtCol;
    rCtx.setLineDash([3, 3]);
    [30, 70].forEach((lvl) => {
      const y = ry(lvl);
      rCtx.beginPath();
      rCtx.moveTo(rPad.l, y);
      rCtx.lineTo(rw - rPad.r, y);
      rCtx.stroke();
      rCtx.fillText(`RSI ${lvl}`, rw - rPad.r + 4, y + 3);
    });
    rCtx.setLineDash([]);

    rCtx.strokeStyle = isDark ? "#58a6ff" : "#1f6feb";
    rCtx.lineWidth = 1.65;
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

  function drawFallbackCanvasPrice() {
    const candles = state.activeCandles;
    const pCanvas = $("#price-chart");
    if (!pCanvas || !candles || !candles.length) return;

    const data = candles.slice(-90);
    const geom = prepCanvas(pCanvas, 240);
    if (!geom) return;
    const { ctx, w, h } = geom;

    const isDark = state.theme === "dark";
    const gridCol = isDark ? "rgba(148,163,184,0.12)" : "rgba(15,23,42,0.08)";
    const txtCol = isDark ? "#94a3b8" : "#64748b";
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
    ctx.strokeStyle = gridCol;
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
      ctx.strokeStyle = bull ? "#10b981" : "#f43f5e";
      ctx.fillStyle = bull ? "#10b981" : "#f43f5e";
      ctx.beginPath();
      ctx.moveTo(x, yOf(hVal));
      ctx.lineTo(x, yOf(lVal));
      ctx.stroke();
      ctx.fillRect(x - bodyW / 2, yOf(Math.max(o, cl)), bodyW, Math.max(1.5, yOf(Math.min(o, cl)) - yOf(Math.max(o, cl))));
    }
    state.chartGeom = { data, pad, step, w };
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
      setVisible(tip, true);
      tip.textContent = `${String(c.date || "").slice(0, 10)} · Aç ${fmtNum(c.open)} · Yük ${fmtNum(c.high)} · Düş ${fmtNum(c.low)} · Kap ${fmtNum(c.close)}`;
    }
    if (!state.scrubRaf) {
      state.scrubRaf = requestAnimationFrame(() => {
        state.scrubRaf = 0;
        drawFallbackCanvasPrice();
      });
    }
  }

  /* -------------------- AI Stock Analyst (v5.0) -------------------- */

  async function loadAiBrief(symOverride = null) {
    const sym = String(symOverride || state.activeReport?.symbol || state.activeSymbol || "THYAO").trim().toUpperCase();
    const out = $("#an-ai-out");
    const modeTag = $("#an-ai-mode");
    const btn = $("#btn-an-ai");
    if (!out) return;
    if (btn) btn.disabled = true;
    out.className = "muted";
    out.innerHTML = `${esc(sym)} için yapay zekâ ve canlı web analizi hazırlanıyor…`;
    try {
      const res = await api(`/api/ai/analyze/${encodeURIComponent(sym)}?timeframe=${encodeURIComponent(state.activeTf || "1d")}`, {
        timeoutMs: 45000
      });
      if (modeTag && res.mode_label_tr) modeTag.textContent = res.mode_label_tr;
      const bullets = Array.isArray(res.summary_bullets) ? res.summary_bullets : [];
      const sources = Array.isArray(res.web_sources) ? res.web_sources.filter((s) => s && s.url) : [];
      const srcHtml = sources.length
        ? `<div class="ai-sources"><span class="ai-src-lbl">Web Kaynakları</span>${sources
            .slice(0, 4)
            .map((s) => `<a class="ai-src-chip" href="${esc(s.url)}" target="_blank" rel="noopener noreferrer">${esc(s.title || "Kaynak")}</a>`)
            .join("")}</div>`
        : "";
      out.dataset.sym = sym;
      out.className = "";
      out.innerHTML = `
        <div class="ai-verdict">${esc(res.verdict_tr || "")}</div>
        <ul class="ai-bullets">${bullets.map((b) => `<li>${esc(b)}</li>`).join("")}</ul>
        <div class="ai-note">${esc(res.risk_note_tr || "")}</div>
        ${srcHtml}`;
    } catch (err) {
      out.className = "neg";
      out.textContent = `AI analizi alınamadı: ${err.message}`;
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  /* -------------------- Portfolio View -------------------- */

  async function loadPortfolio(live = true) {
    try {
      const data = await api(
        `/api/portfolio?live=${live ? "true" : "false"}&chat_id=${encodeURIComponent(state.chatId)}`
      );
      state.portfolio = data;
      updateLivePill(data);
      renderPortfolio(data);
      loadPortfolioDoctor();
    } catch (err) {
      const docBody = $("#pf-doc-body");
      if (docBody && docBody.textContent.includes("hazırlanıyor")) {
        docBody.className = "muted doc-placeholder";
        docBody.textContent = "Portföy verisi geçici olarak alınamadı; yenile butonuna dokunabilirsiniz.";
      }
      toast(`Portföy alınamadı: ${err.message}`, "error");
    }
  }

  async function loadPortfolioDoctor() {
    const badge = $("#pf-doc-badge");
    const body = $("#pf-doc-body");
    if (!body) return;
    try {
      const d = await api(`/api/portfolio/doctor?chat_id=${encodeURIComponent(state.chatId)}`, { timeoutMs: 15000 });
      if (badge) {
        const gCls = d.health_score >= 75 ? "" : d.health_score >= 55 ? "warn-g" : "neg-g";
        badge.className = `doc-grade mono ${gCls}`;
        badge.textContent = `Not ${d.grade} · ${d.health_score}/100`;
      }
      const items = [
        ...(Array.isArray(d.risks) ? d.risks : []),
        ...(Array.isArray(d.strengths) ? d.strengths : []),
        ...(Array.isArray(d.recommendations) ? d.recommendations : [])
      ];
      const optMeta = d.convex_optimization || d.portfolio_optimization || d.rebalance_plan?.convex_optimization || null;
      const matDiag = optMeta?.matrix_diagnostics || d.matrix_diagnostics || d.rebalance_plan?.matrix_diagnostics || null;
      const diagHtml = (matDiag && typeof matDiag === "object" && (matDiag.condition_number !== undefined || matDiag.is_psd !== undefined)) ? (() => {
        const psdOk = matDiag.is_psd !== false;
        const condTxt = num(matDiag.condition_number) !== null ? fmtNum(matDiag.condition_number, 1) : "—";
        const shrinkTxt = num(matDiag.shrinkage_intensity) !== null ? fmtNum(matDiag.shrinkage_intensity, 2) : "—";
        const effNTxt = num(optMeta?.effective_n_risk) !== null ? fmtNum(optMeta.effective_n_risk, 1) : "—";
        const divTxt = num(optMeta?.diversification_ratio) !== null ? fmtNum(optMeta.diversification_ratio, 2) : "—";
        const turnTxt = num(optMeta?.turnover_one_way_pct) !== null ? `${fmtNum(optMeta.turnover_one_way_pct, 1)}%` : "—";
        const costTxt = num(optMeta?.estimated_total_cost_try) !== null ? fmtMoney(optMeta.estimated_total_cost_try) : "—";
        const tone = psdOk ? (matDiag.health === "ILL_CONDITIONED" ? "#f59e0b" : "#10b981") : "#ef4444";
        return `
          <div class="opt-diag-box" style="margin-top:10px;padding:9px 10px;background:rgba(16,185,129,0.06);border-radius:8px;border:1px solid var(--border)">
            <div style="display:flex;justify-content:space-between;align-items:center;font-size:11px;font-weight:700;margin-bottom:6px;gap:6px">
              <span>📐 Konveks Optimizasyon & Matris Teşhisi</span>
              <span class="mono" style="color:${tone};font-size:10px">${psdOk ? "PSD ✓" : "PSD ✗"} · κ=${esc(condTxt)}</span>
            </div>
            <div style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:6px;font-size:10.5px;color:var(--text-muted)">
              <div><span style="opacity:0.8">Shrinkage:</span> <strong class="mono" style="color:var(--text)">${esc(shrinkTxt)}</strong></div>
              <div><span style="opacity:0.8">Etkin N(Risk):</span> <strong class="mono" style="color:var(--text)">${esc(effNTxt)}</strong></div>
              <div><span style="opacity:0.8">Çeşitl.:</span> <strong class="mono" style="color:var(--text)">${esc(divTxt)}x</strong></div>
              <div><span style="opacity:0.8">Devir:</span> <strong class="mono" style="color:var(--text)">${esc(turnTxt)}</strong></div>
              <div><span style="opacity:0.8">Maliyet:</span> <strong class="mono" style="color:var(--text)">${esc(costTxt)}</strong></div>
              <div><span style="opacity:0.8">Yöntem:</span> <strong style="color:var(--text)">${esc(optMeta?.method || matDiag.method || "—")}</strong></div>
            </div>
            ${matDiag.health_label_tr ? `<div style="font-size:10px;color:${tone};margin-top:5px">${esc(matDiag.health_label_tr)}</div>` : ""}
          </div>`;
      })() : "";
      body.className = "";
      body.innerHTML = `
        <div style="font-size:12.5px;font-weight:600;color:var(--text)">${esc(d.verdict_tr || "")}</div>
        ${items.length ? `<ul class="doc-list">${items.slice(0, 5).map((ln) => `<li>${esc(ln)}</li>`).join("")}</ul>` : ""}
        ${diagHtml}
        ${d.rebalance_plan?.rebalance_needed ? `
          <div class="rebalance-box" style="margin-top:12px;padding:10px;background:rgba(245,158,11,0.08);border-radius:8px;border:1px solid rgba(245,158,11,0.2)">
            <div style="font-size:11px;color:var(--warn);font-weight:700;margin-bottom:6px;display:flex;align-items:center;gap:4px">
              ⚖️ Dengeleme & Risk Azaltma Planı
            </div>
            <div style="font-size:11px;margin-bottom:10px;line-height:1.4;color:var(--text-muted)">${esc(d.rebalance_plan.summary_tr)}</div>
            <div style="display:flex;flex-direction:column;gap:6px">
              ${d.rebalance_plan.actions.map(a => `
                <div style="display:flex;justify-content:space-between;align-items:center;font-size:11px;background:var(--card);padding:6px 8px;border-radius:6px;border:1px solid var(--border)">
                  <div style="display:flex;flex-direction:column">
                    <span style="font-weight:700">${esc(a.symbol)}</span>
                    <span style="font-size:10px;color:var(--neg)">-${a.reduce_shares} Lot</span>
                  </div>
                  <button class="btn btn-xs btn-buy" style="padding:2px 8px" onclick="executeSell('${esc(a.symbol)}', ${a.current_price}, ${a.reduce_shares})">Uygula</button>
                </div>
              `).join('')}
            </div>
          </div>
        ` : ''}`;
    } catch {
      body.className = "muted";
      body.textContent = "Portföy doktoru verisi şu an alınamadı.";
    }
  }

  function renderPortfolio(raw) {
    const pf = raw?.summary || raw?.portfolio || raw || {};
    const cash = num(pf.cash ?? pf.cash_balance ?? pf.available_cash, 0);
    const equity = num(pf.total_equity ?? pf.equity, cash);
    const pnl = num(pf.total_pnl ?? pf.pnl, equity - num(pf.initial_capital, equity));
    const pnlPct = num(pf.total_pnl_pct ?? pf.pnl_pct, 0);
    const maxPos = num(pf.max_open_positions ?? pf.max_positions ?? state.settings?.max_open_positions, 8);
    const positions = pf.positions || pf.open_positions || [];
    const history = pf.history || pf.trade_history || pf.closed_trades || [];

    if ($("#pf-limit")) $("#pf-limit").textContent = `${positions.length} / ${maxPos}`;
    if ($("#pf-equity")) $("#pf-equity").textContent = fmtMoney(equity);
    const pnlEl = $("#pf-pnl");
    if (pnlEl) {
      pnlEl.textContent = `${fmtMoney(pnl)} (${fmtPct(pnlPct)})`;
      pnlEl.className = `mono wallet-pnl ${chgClass(pnl)}`;
    }

    const sub = $("#pf-sub-grid");
    if (sub) {
      const invested = num(pf.market_value, Math.max(0, equity - cash));
      const sells = history.filter((t) => String(t.side || "SELL").toUpperCase() === "SELL");
      const wins = sells.filter((t) => num(t.realized_pnl ?? t.pnl, 0) > 0).length;
      const wr = sells.length ? `${Math.round((wins / sells.length) * 100)}%` : "—";
      sub.innerHTML = `
        <div class="pf-kpi"><span>Nakit</span><strong>${esc(fmtMoney(cash))}</strong></div>
        <div class="pf-kpi"><span>Hissede</span><strong>${esc(fmtMoney(invested))}</strong></div>
        <div class="pf-kpi"><span>Gerçekleşen İşlem</span><strong>${sells.length}</strong></div>
        <div class="pf-kpi"><span>Başarı Oranı</span><strong>${wr}</strong></div>`;
    }

    const posEl = $("#pf-pos-list");
    if (posEl) {
      posEl.innerHTML = positions.length
        ? positions
            .map((p) => {
              const sym = p.symbol || p.ticker;
              const sh = num(p.shares ?? p.quantity, 0);
              const avg = num(p.avg_entry ?? p.avg_price ?? p.entry_price, 0);
              const cur = num(p.last_price ?? p.current_price ?? p.price, avg);
              const sl = num(p.stop_loss, 0);
              const tp1 = num(p.tp1, 0);
              const tp2 = num(p.tp2, 0);
              const trailPct = num(p.trailing_stop_pct, 4.0);
              const tp1Hit = Boolean(p.tp1_hit);
              const stopLocked = sl >= avg && avg > 0;
              const uPnl = num(p.unrealized_pnl ?? p.pnl, (cur - avg) * sh);
              const uPct = num(p.unrealized_pnl_pct ?? p.pnl_pct, avg > 0 ? ((cur - avg) / avg) * 100 : 0);
              return `
                <div class="pf-card">
                  <div class="pf-card-top">
                    <button type="button" class="link-sym" data-open-sym="${esc(sym)}">${esc(sym)}</button>
                    <span class="mono ${chgClass(uPnl)}"><strong>${esc(fmtMoney(uPnl))} (${esc(fmtPct(uPct))})</strong></span>
                  </div>
                  <div class="pf-card-sub">${fmtInt(sh)} Lot · Maliyet ${esc(fmtPx(avg))} · Canlı ${esc(fmtPx(cur))}</div>
                  <div class="pf-stop-line mono">
                    <span>Stop ${esc(fmtPx(sl))} (İzleyen %${fmtNum(trailPct, 0)})</span>
                    ${tp1 > 0 ? `<span>· H1 ${esc(fmtPx(tp1))}</span>` : ""}
                    ${tp2 > 0 ? `<span>· H2 ${esc(fmtPx(tp2))}</span>` : ""}
                    ${tp1Hit ? `<span class="pf-shield-tag">TP1 Kâr Alındı (Sıfır Risk)</span>` : (stopLocked ? `<span class="pf-shield-tag">Kâr Kilitli</span>` : "")}
                  </div>
                  <div class="pf-card-actions">
                    <button type="button" class="btn-mini btn-sell" data-sell-sym="${esc(sym)}" data-sell-sh="${sh}" data-sell-px="${cur}">Tamamını Sat</button>
                  </div>
                </div>`;
            })
            .join("")
        : `<div class="empty-msg">Açık sanal pozisyon bulunmuyor. Analiz ekranından alım ekleyebilirsiniz.</div>`;
    }

    const histEl = $("#pf-hist-list");
    if (histEl) {
      histEl.innerHTML = history.length
        ? history
            .slice(0, 15)
            .map((h) => {
              const p = num(h.realized_pnl ?? h.pnl, 0);
              const sym = h.symbol || h.ticker || "";
              const rsn = h.reason || h.exit_reason || h.side || "İşlem";
              const dt = h.executed_at || h.exit_date || h.date || "";
              const isBuy = String(h.side || "").toUpperCase() === "BUY";
              return `
                <div class="hist-row">
                  <div><strong>${esc(sym)}</strong> <span class="muted">${esc(rsn)} ${dt ? `· ${esc(String(dt).slice(0, 10))}` : ""}</span></div>
                  <strong class="${isBuy ? "muted" : chgClass(p)}">${isBuy ? `${fmtInt(h.shares)} lot @ ${esc(fmtPx(h.price))}` : esc(fmtMoney(p))}</strong>
                </div>`;
            })
            .join("")
        : `<div class="empty-msg">Henüz kapanmış işlem geçmişi yok.</div>`;
    }
  }

  /* -------------------- Tools View (Rotation, Catalysts, Custom Screener, Scorecard, Alerts, Backtest, Corr, Settings) -------------------- */

  function switchTool(tool) {
    state.activeTool = tool;
    $$(".tool-tab").forEach((b) => b.classList.toggle("active", b.dataset.tool === tool));
    ["sectors", "catalysts", "custom", "scorecard", "alerts", "backtest", "corr", "settings"].forEach((t) => {
      const el = $(`#tool-${t}`);
      if (!el) return;
      const show = t === tool;
      el.classList.toggle("active", show);
      el.classList.toggle("hidden", !show);
      el.hidden = !show;
      el.style.display = show ? "flex" : "none";
    });
    if (tool === "sectors") renderSectors();
    if (tool === "catalysts") loadCatalystsRadar(false);
    if (tool === "scorecard") loadScorecard();
    if (tool === "alerts") loadAlerts();
    if (tool === "settings") {
      loadSystemHealth();
      loadEvolutionStatus();
      if (!state.settings) loadSettings();
    }
    if (tool === "backtest" && state.btLastEquity) requestAnimationFrame(() => redrawBacktestCharts());
  }

  function applyCustomPreset(preset) {
    const qEl = $("#cs-query");
    const mktEl = $("#cs-mkt");
    const peEl = $("#cs-pe");
    const pbEl = $("#cs-pb");
    const roeEl = $("#cs-roe");
    const rsiEl = $("#cs-rsi");
    const rvolEl = $("#cs-rvol");
    const scEl = $("#cs-score");
    const safeEl = $("#cs-safe");

    if (qEl) qEl.value = "";
    if (mktEl) mktEl.value = "ALL";
    [peEl, pbEl, roeEl, rsiEl, rvolEl, scEl].forEach((el) => {
      if (el) el.value = "";
    });
    if (safeEl) safeEl.checked = false;

    if (preset === "cheap") {
      if (qEl) qEl.value = "BIST 100 ucuz ve kârlı güvenli";
      if (mktEl) mktEl.value = "BIST100";
      if (peEl) peEl.value = "12";
      if (pbEl) pbEl.value = "2.5";
      if (roeEl) roeEl.value = "18";
      if (safeEl) safeEl.checked = true;
    } else if (preset === "dip") {
      if (qEl) qEl.value = "Aşırı satım dip tepki RSI 38 altı";
      if (rsiEl) rsiEl.value = "38";
      if (safeEl) safeEl.checked = true;
    } else if (preset === "vol") {
      if (qEl) qEl.value = "Hacim patlaması RVOL 1.5 üstü yükselen";
      if (rvolEl) rvolEl.value = "1.5";
      if (scEl) scEl.value = "10";
    } else if (preset === "bist30") {
      if (qEl) qEl.value = "BIST 30 güvenli";
      if (mktEl) mktEl.value = "BIST30";
      if (scEl) scEl.value = "10";
      if (safeEl) safeEl.checked = true;
    } else if (preset === "div") {
      if (qEl) qEl.value = "temettü %4 üstü güvenli";
      if (safeEl) safeEl.checked = true;
    }
    runCustomScreener();
  }

  function renderCustomResults(items, totalMatched, out, cnt) {
    if (cnt) cnt.textContent = `${totalMatched ?? items.length} hisse eşleşti`;
    if (!items.length) {
      out.innerHTML = `<div class="empty-msg">Bu kriterlere uyan hisse bulunamadı. Filtreleri biraz gevşetip tekrar deneyin.</div>`;
      return;
    }
    out.innerHTML = items
      .map((it) => {
        const sc = sigClass(it.signal);
        const cc = chgClass(it.change_pct);
        const metaParts = [
          it.sector,
          it.pe_ratio ? `F/K ${fmtNum(it.pe_ratio, 1)}` : "",
          it.pb_ratio ? `PD/DD ${fmtNum(it.pb_ratio, 2)}` : "",
          it.roe_pct ? `ROE %${fmtNum(it.roe_pct, 0)}` : "",
          it.rsi !== undefined && it.rsi !== null ? `RSI ${fmtNum(it.rsi, 0)}` : "",
          it.rvol ? `RVOL ${fmtNum(it.rvol, 1)}x` : ""
        ].filter(Boolean);
        return `
          <div class="cs-row" data-open-sym="${esc(it.symbol)}">
            <div style="min-width:0">
              <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap">
                <strong>${esc(it.symbol)}</strong>
                <span class="sig-pill ${sc}">${esc(sigLabel(it))}</span>
                <span class="mini-tag mono">${fmtInt(it.composite_score)}p</span>
              </div>
              <div class="cs-meta">${esc(metaParts.join(" · "))}</div>
            </div>
            <div style="text-align:right;flex-shrink:0">
              <div class="mono" style="font-weight:700">${esc(fmtPx(it.price, it.price_usd))}</div>
              <div class="mono ${cc}" style="font-size:12px;font-weight:700">${esc(fmtPct(it.change_pct))}</div>
            </div>
          </div>`;
      })
      .join("");
  }

  function filterCustomClientSide(payload) {
    const mkt = String(payload.market || "ALL").toUpperCase();
    return state.items
      .filter((it) => {
        if (mkt === "BIST30" && !it.is_bist30) return false;
        if (mkt === "BIST100" && !it.is_bist100) return false;
        if ((mkt === "STARS" || mkt === "MAIN") && it.submarket !== mkt) return false;
        if (payload.only_safe && (it.safety_risk || it.submarket === "WL" || it.submarket === "PMTP")) return false;
        if (payload.max_pe !== null && (!(num(it.pe_ratio) > 0) || num(it.pe_ratio) > payload.max_pe)) return false;
        if (payload.max_pb !== null && (!(num(it.pb_ratio) > 0) || num(it.pb_ratio) > payload.max_pb)) return false;
        if (payload.min_roe !== null && (num(it.roe_pct) === null || num(it.roe_pct) < payload.min_roe)) return false;
        if (payload.max_rsi !== null && (num(it.rsi) === null || num(it.rsi) > payload.max_rsi)) return false;
        if (payload.min_rvol !== null && (num(it.rvol, 0) < payload.min_rvol)) return false;
        if (payload.min_score !== null && (num(it.composite_score, -999) < payload.min_score)) return false;
        return true;
      })
      .sort((a, b) => num(b.composite_score, -999) - num(a.composite_score, -999));
  }

  async function runCustomScreener() {
    const out = $("#cs-results");
    const cnt = $("#cs-count");
    const btn = $("#btn-cs-run");
    if (!out) return;
    if (btn) btn.disabled = true;
    out.innerHTML = `<div class="empty-msg">649 BIST hissesi kriterlere göre taranıyor…</div>`;

    const numVal = (sel) => {
      const raw = $(sel)?.value;
      if (raw === undefined || raw === null || String(raw).trim() === "") return null;
      const n = Number(raw);
      return Number.isFinite(n) ? n : null;
    };

    const payload = {
      query: $("#cs-query")?.value?.trim() || "",
      market: $("#cs-mkt")?.value || "ALL",
      max_pe: numVal("#cs-pe"),
      max_pb: numVal("#cs-pb"),
      min_roe: numVal("#cs-roe"),
      max_rsi: numVal("#cs-rsi"),
      min_rvol: numVal("#cs-rvol"),
      min_score: numVal("#cs-score"),
      only_safe: Boolean($("#cs-safe")?.checked),
      limit: 50
    };

    try {
      const res = await api("/api/screener/custom", {
        method: "POST",
        body: JSON.stringify(payload),
        timeoutMs: 18000
      });
      const items = Array.isArray(res.items) ? res.items : [];
      renderCustomResults(items, res.total_matched ?? items.length, out, cnt);
    } catch (err) {
      if (state.items.length > 0) {
        const fallback = filterCustomClientSide(payload);
        renderCustomResults(fallback.slice(0, 50), fallback.length, out, cnt);
        toast("Sunucu meşgul; tarama yerel 649 hisse önbelleğiyle anında tamamlandı", "info");
      } else {
        out.innerHTML = `<div class="neg" style="padding:12px">Tarama hatası: ${esc(err.message)}</div>`;
      }
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  async function loadScorecard() {
    const kpiEl = $("#sc-kpis");
    const listEl = $("#sc-list");
    const learnSum = $("#sc-learn-summary");
    const learnGrid = $("#sc-learn-grid");
    if (!listEl) return;
    listEl.innerHTML = `<div class="empty-msg">Canlı sinyal karnesi güncelleniyor…</div>`;
    try {
      const res = await api("/api/signals/scorecard?limit=40");
      const s = res.summary || {};
      if (kpiEl) {
        kpiEl.innerHTML = `
          <div class="kpi-tile"><span>Takip Edilen</span><strong>${fmtInt(s.total_signals)}</strong><small>${fmtInt(s.open_count)} Açık</small></div>
          <div class="kpi-tile"><span>Başarı Oranı</span><strong class="pos">%${fmtNum(s.win_rate_pct, 1)}</strong><small>TP1/TP2 veya Artı</small></div>
          <div class="kpi-tile"><span>Ort. Canlı Getiri</span><strong class="${chgClass(s.avg_return_pct)}">${esc(fmtPct(s.avg_return_pct))}</strong><small>Maks Ort: ${esc(fmtPct(s.avg_max_return_pct))}</small></div>
          <div class="kpi-tile"><span>Hedef / Stop</span><strong>${fmtInt((s.tp1_hit_count || 0) + (s.tp2_hit_count || 0))} / ${fmtInt(s.stop_hit_count)}</strong><small>${s.best_symbol ? `En iyi: ${esc(s.best_symbol)} (${esc(fmtPct(s.best_return_pct))})` : "Canlı takip"}</small></div>`;
      }
      if (learnSum && res.learning_summary_tr) {
        learnSum.textContent = res.learning_summary_tr;
      }
      if (learnGrid) {
        const setups = Object.values(res.setup_stats || {}).sort((a, b) => num(b.weight_multiplier, 1) - num(a.weight_multiplier, 1));
        const sectors = Object.values(res.sector_stats || {})
          .filter((x) => num(x.count, 0) >= 2)
          .sort((a, b) => num(b.weight_multiplier, 1) - num(a.weight_multiplier, 1))
          .slice(0, 4);
        const cards = [
          ...setups.map((st) => {
            const m = num(st.weight_multiplier, 1.0);
            const mCls = m > 1.02 ? "pos" : m < 0.98 ? "neg" : "muted";
            return `
              <div class="learn-card">
                <div class="rot-top">
                  <strong style="font-size:12.5px">${esc(st.label_tr || st.setup_type)}</strong>
                  <span class="mono ${mCls}" style="font-weight:800;font-size:12px">${fmtNum(m, 2)}x</span>
                </div>
                <div class="rot-meta mono">${fmtInt(st.count)} Sinyal · Başarı %${fmtNum(st.win_rate_pct, 0)} · Ort ${esc(fmtPct(st.avg_return_pct))}</div>
              </div>`;
          }),
          ...sectors.map((sc) => {
            const m = num(sc.weight_multiplier, 1.0);
            const mCls = m > 1.02 ? "pos" : m < 0.98 ? "neg" : "muted";
            return `
              <div class="learn-card">
                <div class="rot-top">
                  <strong style="font-size:12.5px">${esc(sc.sector)}</strong>
                  <span class="mono ${mCls}" style="font-weight:800;font-size:12px">${fmtNum(m, 2)}x</span>
                </div>
                <div class="rot-meta mono">${fmtInt(sc.count)} Sinyal · Başarı %${fmtNum(sc.win_rate_pct, 0)} · Ort ${esc(fmtPct(sc.avg_return_pct))}</div>
              </div>`;
          })
        ];
        learnGrid.innerHTML = cards.length
          ? cards.join("")
          : `<div class="muted" style="font-size:12px">Henüz yeterli strateji örneği birikmedi; sinyaller geldikçe adaptif çarpanlar burada görünecek.</div>`;
      }
      const items = Array.isArray(res.items) ? res.items : [];
      if (!items.length) {
        listEl.innerHTML = `<div class="empty-msg">Henüz kaydedilmiş sinyal bulunmuyor.</div>`;
        return;
      }
      listEl.innerHTML = items
        .map((r) => {
          const stCls = `sc-${esc(r.status || "OPEN")}`;
          const retCls = chgClass(r.current_return_pct);
          return `
            <div class="sc-row" data-open-sym="${esc(r.symbol)}">
              <div style="min-width:0">
                <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap">
                  <strong>${esc(r.symbol)}</strong>
                  <span class="sc-badge ${stCls}">${esc(r.status_tr || r.status)}</span>
                  <span class="mini-tag">${esc(r.signal_tr || r.signal)}</span>
                </div>
                <div class="sc-meta">${esc(r.created_date)} · Giriş ₺${fmtNum(r.entry_price)} → ₺${fmtNum(r.last_price)} · TP1 ₺${fmtNum(r.tp1)} · SL ₺${fmtNum(r.stop_loss)}</div>
              </div>
              <div style="text-align:right;flex-shrink:0">
                <div class="mono ${retCls}" style="font-weight:700">${esc(fmtPct(r.current_return_pct))}</div>
                <div class="mono muted" style="font-size:11px">Zirve ${esc(fmtPct(r.max_return_pct))}</div>
              </div>
            </div>`;
        })
        .join("");
    } catch (err) {
      listEl.innerHTML = `<div class="neg" style="padding:12px">Karne yüklenemedi: ${esc(err.message)}</div>`;
    }
  }

  async function loadCatalystsRadar(force = false) {
    const out = $("#cat-list");
    if (!out) return;
    if (!force && state.catalystsData) {
      renderCatalystsTab();
      return;
    }
    out.innerHTML = `<div class="empty-msg">Temettü, bilanço takvimi ve KAP haber fırsatları taranıyor…</div>`;
    try {
      const res = await api("/api/catalysts/radar?include_news=true", { timeoutMs: 18000 });
      state.catalystsData = res;
      renderCatalystsTab();
    } catch (err) {
      out.innerHTML = `<div class="neg" style="padding:12px">Katalizör radarı yüklenemedi: ${esc(err.message)}</div>`;
    }
  }

  function renderCatalystsTab() {
    const out = $("#cat-list");
    const lbl = $("#cat-head-lbl");
    const d = state.catalystsData;
    if (!out || !d) return;
    const tab = state.catTab || "dividends";
    $$("#cat-subtabs .cat-subtab").forEach((b) => b.classList.toggle("active", b.dataset.cat === tab));

    const titles = {
      dividends: "Temettü Şampiyonları (En Yüksek Verim %)",
      earnings: "Yaklaşan Bilanço Takvimi (Önümüzdeki 45 Gün)",
      news: "Haber-Destekli Fırsatlar (KAP Etki Puanlı)",
      growth: "Bilanço Büyüme Yıldızları (Ciro + HBK)"
    };
    if (lbl) lbl.textContent = titles[tab] || "Katalizör Radarı";

    if (tab === "news") {
      const list = Array.isArray(d.news_opportunities) ? d.news_opportunities : [];
      if (!list.length) {
        out.innerHTML = `<div class="empty-msg">Şu an öne çıkan KAP/haber katalizörü tespit edilmedi.</div>`;
        return;
      }
      out.innerHTML = list
        .map((x) => {
          const pts = num(x.news_impact_pts, 0);
          const ptsTag =
            pts > 0
              ? `<span class="news-pts-pos mono">+${fmtNum(pts, 1)}p Haber</span>`
              : pts < 0
                ? `<span class="news-pts-neg mono">${fmtNum(pts, 1)}p Haber</span>`
                : `<span class="mini-tag mono">Nötr Haber</span>`;
          return `
            <div class="cat-row" data-open-sym="${esc(x.symbol)}">
              <div style="min-width:0">
                <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap">
                  <strong>${esc(x.symbol)}</strong>
                  <span class="sig-pill ${sigClass(x.signal)}">${esc(x.signal_tr || x.signal)}</span>
                  ${ptsTag}
                  <span class="mini-tag mono">Skor ${fmtInt(x.adjusted_score)}</span>
                </div>
                <div class="cat-hl">${esc(x.top_headline || "")}</div>
              </div>
              <div style="text-align:right;flex-shrink:0">
                <div class="mono" style="font-weight:700">${esc(fmtPx(x.price))}</div>
                <div class="mono ${chgClass(x.change_pct)}" style="font-size:12px;font-weight:700">${esc(fmtPct(x.change_pct))}</div>
              </div>
            </div>`;
        })
        .join("");
      return;
    }

    const list =
      tab === "earnings"
        ? d.upcoming_earnings || []
        : tab === "growth"
          ? d.growth_leaders || []
          : d.dividends || [];
    if (!list.length) {
      out.innerHTML = `<div class="empty-msg">Bu kategoride şu an eşleşen hisse bulunmuyor.</div>`;
      return;
    }
    out.innerHTML = list
      .map((it) => {
        const badge =
          tab === "dividends"
            ? `<span class="news-pts-pos mono">Verim %${fmtNum(it.dividend_yield_pct, 1)}</span>`
            : tab === "earnings"
              ? `<span class="mini-tag mono">${fmtInt(it.days_to_earnings)} gün (${esc(it.next_earnings_date || "")})</span>`
              : `<span class="news-pts-pos mono">HBK ${esc(fmtPct(it.eps_growth_pct))}</span>`;
        const meta = [
          it.sector,
          it.pe_ratio ? `F/K ${fmtNum(it.pe_ratio, 1)}` : "",
          it.roe_pct ? `ROE %${fmtNum(it.roe_pct, 0)}` : "",
          it.revenue_growth_pct ? `Ciro ${fmtPct(it.revenue_growth_pct)}` : "",
          it.fund_grade ? `Not ${it.fund_grade}` : ""
        ].filter(Boolean);
        return `
          <div class="cat-row" data-open-sym="${esc(it.symbol)}">
            <div style="min-width:0">
              <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap">
                <strong>${esc(it.symbol)}</strong>
                ${badge}
                <span class="sig-pill ${sigClass(it.signal)}">${esc(sigLabel(it))}</span>
              </div>
              <div class="cat-hl">${esc(meta.join(" · "))}</div>
            </div>
            <div style="text-align:right;flex-shrink:0">
              <div class="mono" style="font-weight:700">${esc(fmtPx(it.price, it.price_usd))}</div>
              <div class="mono ${chgClass(it.change_pct)}" style="font-size:12px;font-weight:700">${esc(fmtPct(it.change_pct))}</div>
            </div>
          </div>`;
      })
      .join("");
  }

  async function loadSystemHealth() {
    try {
      const h = await api("/api/health");
      if ($("#sys-db-badge")) {
        $("#sys-db-badge").textContent = `Veritabanı: ${h.db_backend || "Yerel SQLite"}`;
      }
      if ($("#sys-ai-badge")) {
        $("#sys-ai-badge").textContent = `AI Motoru: ${h.ai_engine || "Quant AI"}`;
      }
    } catch {
      /* ignore */
    }
  }

  function setAlphaExpanded(open) {
    state.alphaOpen = Boolean(open);
    const card = $("#alpha-card");
    if (card) card.classList.toggle("is-compact", !state.alphaOpen);
    setVisible($("#alpha-body"), state.alphaOpen);
    setVisible($("#btn-alpha-close"), state.alphaOpen);
    const btn = $("#btn-alpha-load");
    if (btn && !btn.disabled) {
      btn.textContent = state.alphaOpen ? "Yenile" : "En İyi 5'i Tara";
    }
  }

  async function loadAlphaPicks(forceRefresh = false) {
    const listEl = $("#alpha-list");
    const noteEl = $("#alpha-note");
    const btn = $("#btn-alpha-load");
    if (!listEl) return;
    setAlphaExpanded(true);
    if (btn) {
      btn.disabled = true;
      btn.textContent = "Taranıyor…";
    }
    listEl.innerHTML = `<div class="muted" style="font-size:12.5px;padding:8px 0">649 hisse 3'lü ML + Beklenen Getiri (EV%) hunisinden geçiriliyor…</div>`;
    try {
      const res = await api(`/api/alpha/picks?top_n=5&refresh=${forceRefresh ? "true" : "false"}`, { timeoutMs: 25000 });
      if (noteEl && res.ai_council_note) {
        noteEl.textContent = res.ai_council_note;
      }
      const picks = Array.isArray(res.picks) ? res.picks : [];
      if (!picks.length) {
        listEl.innerHTML = `<div class="muted" style="font-size:12.5px;padding:8px 0">Bugün sıkı ML + EV% filtresini geçen kurulum bulunamadı.</div>`;
        return;
      }
      listEl.innerHTML = picks
        .map((p) => {
          const tp = p.trade_plan || {};
          const evPos = num(p.expected_value_pct, 0) > 0;
          const cc = chgClass(p.change_pct);
          return `
            <div class="alpha-item" data-open-sym="${esc(p.symbol)}">
              <div class="alpha-head">
                <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap">
                  <strong style="font-size:14.5px">${esc(p.symbol)}</strong>
                  <span class="alpha-score-badge mono">Alpha ${fmtNum(p.alpha_score, 0)}</span>
                  <span class="mini-tag">${esc(p.setup_label_tr || p.setup_type)}</span>
                </div>
                <div style="text-align:right">
                  <div class="mono" style="font-weight:700">${esc(fmtPx(p.price, p.price_usd))}</div>
                  <div class="mono ${cc}" style="font-size:11.5px;font-weight:700">${esc(fmtPct(p.change_pct))}</div>
                </div>
              </div>
              <div class="alpha-metrics mono">
                <span class="alpha-pill">ML %${fmtNum(p.win_probability_pct, 0)}</span>
                <span class="alpha-pill ${evPos ? "ev-pos" : ""}">EV ${esc(fmtPct(p.expected_value_pct))}</span>
                <span class="alpha-pill">R:R ${fmtNum(p.rr_ratio, 2)}x</span>
                <span class="alpha-pill">H1 ${esc(fmtPx(tp.take_profit_1))}</span>
                <span class="alpha-pill">SL ${esc(fmtPx(tp.stop_loss))}</span>
              </div>
              <div class="alpha-why">${esc(p.rationale_tr || "")}</div>
            </div>`;
        })
        .join("");
    } catch (err) {
      listEl.innerHTML = `<div class="neg" style="font-size:12.5px;padding:6px 0">AI Alpha taraması başarısız: ${esc(err.message)}</div>`;
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.textContent = state.alphaOpen ? "Yenile" : "En İyi 5'i Tara";
      }
    }
  }

  async function loadSubscriptions() {
    try {
      const sub = await api(`/api/subscriptions?chat_id=${encodeURIComponent(state.chatId)}`);
      if ($("#sub-morning-chk")) $("#sub-morning-chk").checked = Boolean(sub.morning_enabled);
      if ($("#sub-evening-chk")) $("#sub-evening-chk").checked = Boolean(sub.evening_enabled);
    } catch {
      /* ignore */
    }
  }

  async function saveSubscriptions() {
    const morning = Boolean($("#sub-morning-chk")?.checked);
    const evening = Boolean($("#sub-evening-chk")?.checked);
    try {
      await api("/api/subscriptions", {
        method: "POST",
        body: JSON.stringify({
          chat_id: state.chatId,
          morning_enabled: morning,
          evening_enabled: evening
        })
      });
      toast("Telegram AI Bülten abonelik ayarların kaydedildi", "success");
    } catch (err) {
      toast(`Abonelik kaydedilemedi: ${err.message}`, "error");
    }
  }

  function initPwa() {
    if ("serviceWorker" in navigator) {
      navigator.serviceWorker.register("/sw.js").catch(() => {});
    }
    window.addEventListener("beforeinstallprompt", (e) => {
      e.preventDefault();
      state.pwaPrompt = e;
      setVisible($("#btn-pwa-install"), true);
    });
  }

  function switchBtMode(mode) {
    state.activeBtMode = mode;
    $$(".bt-mode").forEach((b) => b.classList.toggle("active", b.dataset.bt === mode));
    ["single", "portfolio", "walkforward"].forEach((m) => {
      const f = $(`#bt-form-${m}`);
      if (!f) return;
      const show = m === mode;
      f.classList.toggle("active", show);
      f.classList.toggle("hidden", !show);
      f.hidden = !show;
      f.style.display = show ? "" : "none";
    });
  }

  function heatColor(pct) {
    const v = num(pct, 0);
    if (v >= 2.5) return "#047857";
    if (v >= 1.2) return "#059669";
    if (v >= 0.3) return "#15803d";
    if (v <= -2.5) return "#be123c";
    if (v <= -1.2) return "#dc2626";
    if (v <= -0.3) return "#991b1b";
    return "#27303f";
  }

  function renderSectorHeatmap(secs) {
    const hm = $("#sector-heatmap");
    if (!hm) return;
    if (!Array.isArray(secs) || !secs.length) {
      hm.innerHTML = `<div class="muted">Isı haritası hazırlanıyor…</div>`;
      return;
    }
    const byCap = [...secs].sort((a, b) => num(b.total_mcap_try, b.count) - num(a.total_mcap_try, a.count)).slice(0, 12);
    hm.innerHTML = byCap
      .map((s, idx) => {
        const szCls = idx < 3 ? "hm-lg" : idx < 6 ? "hm-md" : "hm-sm";
        const bg = heatColor(s.avg_change_pct);
        return `
          <button type="button" class="hm-tile ${szCls}" style="background:${bg}" data-sec="${esc(s.sector)}">
            <div class="hm-name">${esc(s.sector)}</div>
            <div>
              <div class="hm-chg mono">${esc(fmtPct(s.avg_change_pct))}</div>
              <div class="hm-sub">${fmtInt(s.count)} Hisse${s.top_symbol ? ` · ${esc(s.top_symbol)}` : ""}</div>
            </div>
          </button>`;
      })
      .join("");
  }

  function renderSectorRotation(secs) {
    const box = $("#rotation-list");
    if (!box) return;
    if (!Array.isArray(secs) || !secs.length) {
      box.innerHTML = `<div class="muted" style="font-size:12px">Rotasyon radarı hazırlanıyor…</div>`;
      return;
    }
    const ranked = [...secs]
      .sort((a, b) => num(b.money_flow_score, 50) - num(a.money_flow_score, 50))
      .slice(0, 8);
    box.innerHTML = ranked
      .map((s) => {
        const mf = Math.max(0, Math.min(100, num(s.money_flow_score, 50)));
        const phase = String(s.rotation_phase || "LEADING");
        const phaseShort =
          phase === "LEADING"
            ? "Lider"
            : phase === "IMPROVING"
              ? "Güçleniyor"
              : phase === "WEAKENING"
                ? "Zayıflıyor"
                : "Geride";
        const barCol =
          phase === "LEADING"
            ? "var(--buy)"
            : phase === "IMPROVING"
              ? "var(--primary)"
              : phase === "WEAKENING"
                ? "var(--hold)"
                : "var(--sell)";
        return `
          <button type="button" class="rot-card" data-sec="${esc(s.sector)}">
            <div class="rot-top">
              <strong style="font-size:12.5px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(s.sector)}</strong>
              <span class="rot-badge rot-${esc(phase)}">${esc(phaseShort)}</span>
            </div>
            <div class="rot-bar"><span style="width:${mf}%;background:${barCol}"></span></div>
            <div class="rot-meta mono">
              <span class="rot-metric">Akış ${fmtNum(mf, 0)}</span>
              <span class="rot-metric">1H ${esc(fmtPct(s.avg_perf_1w_pct))}</span>
              <span class="rot-metric">RS ${esc(fmtPct(s.rs_vs_xu100_1m))}</span>
              <span class="rot-metric">RVOL ${fmtNum(s.avg_rvol, 1)}x</span>
            </div>
          </button>`;
      })
      .join("");
  }

  function renderSectors() {
    const grid = $("#sector-grid");
    const secs = state.marketData?.sectors;
    renderSectorRotation(secs);
    renderSectorHeatmap(secs);
    if (!grid) return;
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
            <div class="sec-meta">${fmtInt(s.count)} Hisse · Akış ${fmtNum(s.money_flow_score, 0)} · 1H ${esc(fmtPct(s.avg_perf_1w_pct))}</div>
            ${s.top_symbol ? `<div class="sec-lead">Lider: ${esc(s.top_symbol)} (${esc(fmtPct(s.top_change_pct))})</div>` : ""}
          </button>`;
      })
      .join("");
  }

  function renderStressTestReport(rep) {
    if (!rep) return;
    const mc = rep.monte_carlo || {};
    if ($("#st-var95")) $("#st-var95").textContent = mc.var_95_pct !== undefined ? `-%${fmtNum(mc.var_95_pct, 2)} (${fmtMoney(mc.var_95_try || 0, true)})` : "—";
    if ($("#st-es95")) $("#st-es95").textContent = mc.es_95_pct !== undefined ? `-%${fmtNum(mc.es_95_pct, 2)} (${fmtMoney(mc.es_95_try || 0, true)})` : "—";
    if ($("#st-var99")) $("#st-var99").textContent = mc.var_99_pct !== undefined ? `-%${fmtNum(mc.var_99_pct, 2)} (${fmtMoney(mc.var_99_try || 0, true)})` : "—";
    if ($("#st-es99")) $("#st-es99").textContent = mc.es_99_pct !== undefined ? `-%${fmtNum(mc.es_99_pct, 2)} (${fmtMoney(mc.es_99_try || 0, true)})` : "—";
    if ($("#stress-summary") && rep.summary_tr) $("#stress-summary").textContent = rep.summary_tr;

    const badge = $("#stress-badge");
    if (badge) {
      const r = String(rep.risk_rating || "MODERATE").toUpperCase();
      badge.textContent = r;
      badge.className = `macro-risk-badge ${r === "EXTREME" || r === "HIGH" ? "tone-bear" : (r === "LOW" ? "tone-bull" : "tone-caution")}`;
    }
    const tailNote = $("#stress-tail-note");
    if (tailNote) {
      const cmp = rep.fat_tail_comparison || {};
      const extra = num(cmp.es_99_diff_pct, 0);
      tailNote.textContent = `${rep.source === "benchmark_fallback" ? "Örnek BIST30 sepeti · " : ""}Model: ${String(mc.distribution || "student_t").toUpperCase()} · Fat-Tail ES99 Farkı: ${extra >= 0 ? "+" : ""}${fmtNum(extra, 2)} puan · Kuyruk ≥%10 Kayıp: %${fmtNum(mc.prob_loss_10_pct || 0, 1)}`;
    }

    const tbody = $("#stress-scenarios-tbody");
    if (tbody) {
      const list = Array.isArray(rep.scenarios) ? rep.scenarios : [];
      tbody.innerHTML = list.length ? list.map((s) => {
        const netCls = num(s.net_loss_pct, 0) >= 25 ? "neg" : (num(s.net_loss_pct, 0) >= 12 ? "" : "pos");
        return `<tr style="border-bottom:1px solid rgba(148,163,184,.12)">
          <td style="padding:6px 4px"><strong>${esc(s.name_tr || s.scenario_id)}</strong></td>
          <td style="padding:6px 4px" class="mono neg">${fmtNum(s.equity_shock_pct, 0)}%</td>
          <td style="padding:6px 4px" class="mono">${num(s.fx_shock_pct, 0) >= 0 ? "+" : ""}${fmtNum(s.fx_shock_pct, 0)}%</td>
          <td style="padding:6px 4px" class="mono neg">-${fmtMoney(s.gross_loss_try || 0, true)} (-%${fmtNum(s.gross_loss_pct || 0, 1)})</td>
          <td style="padding:6px 4px" class="mono pos">+${fmtMoney(s.viop_hedge_pnl_try || 0, true)}</td>
          <td style="padding:6px 4px" class="mono ${netCls}">-${fmtMoney(s.net_loss_try || 0, true)} (-%${fmtNum(s.net_loss_pct || 0, 1)})</td>
        </tr>`;
      }).join("") : `<tr><td colspan="6" style="padding:8px 4px;text-align:center;opacity:.6">Senaryo sonucu yok.</td></tr>`;
    }

    const cvarEl = $("#stress-component-var");
    if (cvarEl) {
      const comps = Array.isArray(rep.component_var) ? rep.component_var.slice(0, 8) : [];
      cvarEl.innerHTML = comps.map((c) => `<span class="fx-chip mono"><strong>${esc(c.symbol)}</strong> %${fmtNum(c.contribution_pct, 1)}</span>`).join("");
    }
  }

  async function runStressTestUI() {
    const btn = $("#btn-run-stress");
    if (btn) { btn.disabled = true; btn.textContent = "Hesaplanıyor…"; }
    try {
      const dist = $("#stress-dist")?.value || "student_t";
      const corr = parseFloat($("#stress-corr")?.value || "0.35");
      const rep = await api("/api/risk/stress-test", {
        method: "POST",
        body: JSON.stringify({
          chat_id: state.chatId || "default",
          distribution: dist,
          correlation_shock: Number.isFinite(corr) ? corr : 0.35,
          simulations: 1500,
          horizon_days: 10,
          use_benchmark_if_empty: true
        })
      });
      renderStressTestReport(rep);
    } catch (err) {
      if ($("#stress-summary")) $("#stress-summary").textContent = `Stres testi hatası: ${err.message || err}`;
    } finally {
      if (btn) { btn.disabled = false; btn.textContent = "Stres Testi"; }
    }
  }

  document.addEventListener("click", (e) => {
    if (e.target && e.target.closest && e.target.closest("#btn-run-stress")) {
      runStressTestUI();
    }
    if (e.target && e.target.closest && e.target.closest("#btn-run-pit-diag")) {
      runPitDiagnosis("single");
    }
    if (e.target && e.target.closest && e.target.closest("#btn-run-pit-port")) {
      runPitDiagnosis("portfolio");
    }
  });

  function renderPitComparisonChart(pitRet, naiveRet, biasDelta) {
    const el = $("#pit-diag-chart");
    if (!el) return;
    const maxAbs = Math.max(Math.abs(pitRet), Math.abs(naiveRet), 10);
    const wPit = Math.min(100, Math.round((Math.abs(pitRet) / maxAbs) * 100));
    const wNaive = Math.min(100, Math.round((Math.abs(naiveRet) / maxAbs) * 100));
    const pitColor = pitRet >= 0 ? "#10b981" : "#ff4558";
    const naiveColor = naiveRet >= 0 ? "#4da3ff" : "#f59e0b";
    el.innerHTML = `
      <svg viewBox="0 0 360 72" style="width:100%;height:72px;display:block" aria-label="PIT vs Non-PIT Getiri Grafiği">
        <text x="4" y="18" fill="currentColor" font-size="11" opacity="0.8">PIT (${esc(fmtPct(pitRet))})</text>
        <rect x="125" y="8" width="${Math.max(4, Math.round(wPit * 2.1))}" height="14" rx="4" fill="${pitColor}" />
        <text x="4" y="42" fill="currentColor" font-size="11" opacity="0.8">Non-PIT (${esc(fmtPct(naiveRet))})</text>
        <rect x="125" y="32" width="${Math.max(4, Math.round(wNaive * 2.1))}" height="14" rx="4" fill="${naiveColor}" />
        <text x="4" y="64" fill="currentColor" font-size="11" opacity="0.75">Look-Ahead / Hayatta Kalma Yanlılık Farkı: ${esc(fmtPct(biasDelta))}</text>
      </svg>`;
  }

  async function runPitDiagnosis(mode = "single") {
    const statusEl = $("#pit-diag-status");
    const kpisEl = $("#pit-diag-kpis");
    const univEl = $("#pit-universe-summary");
    const sym = ($("#pit-symbol")?.value || state.activeSymbol || "THYAO").trim().toUpperCase();
    const asOfRaw = $("#pit-as-of-date")?.value || "";
    const univ = ($("#pit-universe")?.value || "bist30").trim();
    if (statusEl) statusEl.textContent = "Bi-temporal PIT teşhisi hesaplanıyor…";
    try {
      if (mode === "portfolio") {
        const diag = await api("/api/pit/portfolio-diagnose", {
          method: "POST",
          body: JSON.stringify({
            universe: univ,
            as_of_date: asOfRaw || null
          })
        });
        const uInfo = await api(`/api/pit/universe?as_of=${encodeURIComponent(diag.as_of_date)}&index_name=${encodeURIComponent(univ)}`);
        if (kpisEl) {
          kpisEl.innerHTML = `
            <div class="kpi-tile"><span>PIT Portföy Getiri</span><strong class="${chgClass(diag.pit_total_return_pct)}">${esc(fmtPct(diag.pit_total_return_pct))}</strong></div>
            <div class="kpi-tile"><span>Non-PIT Getiri</span><strong class="${chgClass(diag.naive_total_return_pct)}">${esc(fmtPct(diag.naive_total_return_pct))}</strong></div>
            <div class="kpi-tile"><span>Hayatta Kalma Yanlılığı</span><strong class="${chgClass(-diag.survivorship_lookahead_bias_pct)}">${esc(fmtPct(diag.survivorship_lookahead_bias_pct))}</strong></div>
            <div class="kpi-tile"><span>PIT / Naive Hisse</span><strong>${fmtInt(diag.pit_symbols_tested)} / ${fmtInt(diag.naive_symbols_tested)}</strong></div>
            <div class="kpi-tile"><span>PIT Sharpe</span><strong>${fmtNum(diag.pit_sharpe, 2)}</strong></div>
            <div class="kpi-tile"><span>Delisted Dahil</span><strong>${fmtInt((diag.pit_diagnostics?.delisted_included || []).length)}</strong></div>`;
        }
        renderPitComparisonChart(num(diag.pit_total_return_pct, 0), num(diag.naive_total_return_pct, 0), num(diag.survivorship_lookahead_bias_pct, 0));
        if (univEl) {
          univEl.textContent = `As-Of ${diag.as_of_date} | Kayıtlı PIT Evren: ${fmtInt(uInfo.count)} hisse | Delisted: ${fmtInt(uInfo.delisted_count)}`;
        }
        if (statusEl) statusEl.textContent = `Portföy PIT teşhisi tamamlandı (${diag.as_of_date}).`;
      } else {
        const cmp = await api("/api/pit/compare", {
          method: "POST",
          body: JSON.stringify({
            symbol: sym,
            as_of_date: asOfRaw || null
          })
        });
        if (kpisEl) {
          kpisEl.innerHTML = `
            <div class="kpi-tile"><span>PIT Getiri (${esc(cmp.symbol)})</span><strong class="${chgClass(cmp.pit_total_return_pct)}">${esc(fmtPct(cmp.pit_total_return_pct))}</strong></div>
            <div class="kpi-tile"><span>Non-PIT Getiri</span><strong class="${chgClass(cmp.naive_total_return_pct)}">${esc(fmtPct(cmp.naive_total_return_pct))}</strong></div>
            <div class="kpi-tile"><span>Look-Ahead Yanlılığı</span><strong class="${chgClass(-cmp.lookahead_bias_delta_pct)}">${esc(fmtPct(cmp.lookahead_bias_delta_pct))}</strong></div>
            <div class="kpi-tile"><span>PIT / Naive Sharpe</span><strong>${fmtNum(cmp.pit_sharpe, 2)} / ${fmtNum(cmp.naive_sharpe, 2)}</strong></div>
            <div class="kpi-tile"><span>Kesilen Bar</span><strong>${fmtInt(cmp.pit_diagnostics?.bars_truncated || 0)}</strong></div>
            <div class="kpi-tile"><span>Kurumsal İşlem</span><strong>${fmtInt(cmp.pit_diagnostics?.actions_applied || 0)}</strong></div>`;
        }
        renderPitComparisonChart(num(cmp.pit_total_return_pct, 0), num(cmp.naive_total_return_pct, 0), num(cmp.lookahead_bias_delta_pct, 0));
        if (univEl) {
          univEl.textContent = `As-Of ${cmp.as_of_date} | Delisted: ${cmp.is_delisted_at ? "Evet" : "Hayır"} | PIT Bar: ${fmtInt(cmp.pit_bars)} vs Naive: ${fmtInt(cmp.naive_bars)}`;
        }
        if (statusEl) statusEl.textContent = `${cmp.symbol} PIT vs Non-PIT karşılaştırması tamamlandı (${cmp.as_of_date}).`;
      }
    } catch (err) {
      if (statusEl) statusEl.textContent = `PIT teşhis hatası: ${err.message || err}`;
    }
  }

  function renderBacktestOutput(res, label) {
    const m = res?.backtest || res?.portfolio_backtest || res?.walk_forward || res?.metrics || res?.summary || res || {};
    const kpis = $("#bt-kpis");
    if (kpis) {
      if (m.compounded_oos_return_pct !== undefined) {
        kpis.innerHTML = `
          <div class="kpi-tile"><span>Bileşik OOS Getiri</span><strong class="${chgClass(m.compounded_oos_return_pct)}">${esc(fmtPct(m.compounded_oos_return_pct))}</strong></div>
          <div class="kpi-tile"><span>Ort. OOS Getiri</span><strong class="${chgClass(m.avg_oos_return_pct)}">${esc(fmtPct(m.avg_oos_return_pct))}</strong></div>
          <div class="kpi-tile"><span>Al &amp; Tut (B&amp;H)</span><strong>${esc(fmtPct(m.compounded_bh_return_pct))}</strong></div>
          <div class="kpi-tile"><span>Verimlilik Oranı</span><strong>${fmtNum(m.oos_efficiency_ratio, 2)}</strong></div>
          <div class="kpi-tile"><span>Test Penceresi</span><strong>${fmtInt(m.folds_count)} Fold</strong></div>
          <div class="kpi-tile"><span>Aşırı Uyum Riski</span><strong>${esc(m.overfitting_risk_tr || "—")}</strong></div>`;
      } else {
        const ret = num(m.total_return_pct);
        const wr = num(m.win_rate_pct ?? m.win_rate);
        const dd = num(m.max_drawdown_pct);
        const sharpe = num(m.sharpe_ratio ?? m.sharpe);
        const trades = num(m.total_trades ?? m.num_trades);
        const fin = num(m.final_equity ?? m.ending_capital);
        const ppf = num(m.ppf_interest_earned_try);
        kpis.innerHTML = `
          <div class="kpi-tile"><span>Toplam Getiri</span><strong class="${chgClass(ret)}">${esc(fmtPct(ret))}</strong></div>
          <div class="kpi-tile"><span>Kazanma Oranı</span><strong>${wr !== null ? `%${fmtNum(wr <= 1 && wr > 0 ? wr * 100 : wr, 1)}` : "—"}</strong></div>
          <div class="kpi-tile"><span>Max Düşüş (DD)</span><strong class="neg">-${fmtNum(Math.abs(dd || 0), 2)}%</strong></div>
          <div class="kpi-tile"><span>Sharpe Oranı</span><strong>${sharpe !== null ? fmtNum(sharpe, 2) : "—"}</strong></div>
          <div class="kpi-tile"><span>İşlem Sayısı</span><strong>${trades !== null ? fmtInt(trades) : "—"}</strong></div>
          <div class="kpi-tile"><span>${ppf ? "Nakit PPF Getirisi" : "Bitiş Sermayesi"}</span><strong>${ppf ? esc(fmtMoney(ppf)) : (fin !== null ? esc(fmtMoney(fin)) : "—")}</strong></div>
          ${m.var_95 !== undefined ? `<div class="kpi-tile"><span>VaR %95 / %99</span><strong class="neg">-%${fmtNum(m.var_95, 2)} / -%${fmtNum(m.var_99, 2)}</strong></div>` : ""}
          ${m.es_95 !== undefined ? `<div class="kpi-tile"><span>ES (CVaR) %95 / %99</span><strong class="neg">-%${fmtNum(m.es_95, 2)} / -%${fmtNum(m.es_99, 2)}</strong></div>` : ""}
          ${m.pit_enabled ? `<div class="kpi-tile"><span>PIT İzolasyonu</span><strong class="pos">${esc(m.pit_as_of_date || "Aktif")} (${fmtInt(m.pit_diagnostics?.actions_applied || 0)} aksiyon)</strong></div>` : ""}
          ${m.pit_diagnostics?.bars_truncated ? `<div class="kpi-tile"><span>Kesilen Gelecek Bar</span><strong>${fmtInt(m.pit_diagnostics.bars_truncated)}</strong></div>` : ""}
          ${Array.isArray(m.pit_diagnostics?.delisted_included) && m.pit_diagnostics.delisted_included.length ? `<div class="kpi-tile"><span>Delisted Dahil</span><strong>${fmtInt(m.pit_diagnostics.delisted_included.length)} hisse</strong></div>` : ""}`;
      }
    }

    const eq = m?.equity_curve || res?.equity_curve || null;
    const mc = res?.monte_carlo || m?.monte_carlo || null;
    state.btLastEquity = Array.isArray(eq) && eq.length ? eq : null;
    state.btLastMc = mc || null;

    if ($("#bt-chart-lbl")) $("#bt-chart-lbl").textContent = label || "Sermaye Eğrisi";
    setVisible($("#bt-charts-wrap"), Boolean(state.btLastEquity || state.btLastMc));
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
        ctx.strokeStyle = "#2f81f7";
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
    const bands = Array.isArray(mc?.equity_bands) ? mc.equity_bands : null;
    const showMc = Boolean(mc && (mc.median_final_equity !== undefined || bands));
    setVisible(mcLbl, showMc);
    setVisible(mcChart, showMc);
    if (showMc && mcChart) {
      if (mcLbl) {
        mcLbl.textContent = mc.median_final_equity
          ? `Medyan: ${fmtMoney(mc.median_final_equity)} · %5 Alt: ${fmtMoney(mc.p5_worst_equity)} · Kâr Olasılığı %${fmtNum(mc.prob_profit_pct, 0)}`
          : "Monte Carlo Simülasyonu";
      }
      const geom = prepCanvas(mcChart, 150);
      if (geom && bands && bands.length) {
        const { ctx, w, h } = geom;
        const p5 = bands.map((b) => num(b.p5 ?? b.low, 0));
        const p50 = bands.map((b) => num(b.p50 ?? b.median, 0));
        const p95 = bands.map((b) => num(b.p95 ?? b.high, 0));
        const lo = Math.min(...p5);
        const hi = Math.max(...p95);
        const span = Math.max(1, hi - lo);
        const pad = 14;
        const xAt = (i) => pad + (i / Math.max(1, bands.length - 1)) * (w - pad * 2);
        const yAt = (v) => pad + ((hi - v) / span) * (h - pad * 2);

        ctx.clearRect(0, 0, w, h);
        ctx.fillStyle = "rgba(16, 185, 129, 0.16)";
        ctx.beginPath();
        p95.forEach((v, i) => (i === 0 ? ctx.moveTo(xAt(i), yAt(v)) : ctx.lineTo(xAt(i), yAt(v))));
        for (let i = p5.length - 1; i >= 0; i--) ctx.lineTo(xAt(i), yAt(p5[i]));
        ctx.closePath();
        ctx.fill();

        ctx.strokeStyle = "#10b981";
        ctx.lineWidth = 2;
        ctx.beginPath();
        p50.forEach((v, i) => (i === 0 ? ctx.moveTo(xAt(i), yAt(v)) : ctx.lineTo(xAt(i), yAt(v))));
        ctx.stroke();
      }
    }
  }

  async function runSingleBacktest(symOverride) {
    const sym = String(symOverride || $("#bt-sym")?.value || "TUPRS").trim().toUpperCase();
    const per = $("#bt-per")?.value || "2y";
    const cap = Number($("#bt-cap")?.value || 250000);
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
    const period = $("#pbt-p")?.value || "2y";
    const ppf = Number($("#pbt-ppf")?.value || 42);
    const btn = $("#btn-run-pbt");
    if (btn) btn.disabled = true;
    try {
      const res = await api("/api/backtest/portfolio", {
        method: "POST",
        body: JSON.stringify({ universe, period, annual_ppf_rate_pct: ppf })
      });
      renderBacktestOutput(res, `Portföy Backtest (${universe.toUpperCase()})`);
    } catch (err) {
      toast(`Portföy testi hatası: ${err.message}`, "error");
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  async function runWalkForward() {
    const symbol = String($("#wf-sym")?.value || "ASELS").trim().toUpperCase();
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
      const rawMat = data.matrix;
      let labels = Array.isArray(data.symbols) ? data.symbols : [];
      if (!labels.length && rawMat && typeof rawMat === "object" && !Array.isArray(rawMat)) {
        labels = Object.keys(rawMat);
      }
      if (!labels.length || !rawMat) {
        out.innerHTML = `<div class="muted">Korelasyon verisi oluşturulamadı.</div>`;
        return;
      }

      const rowsHtml = labels
        .map((rSym, i) => {
          const cells = labels
            .map((cSym, j) => {
              const v = Array.isArray(rawMat) ? num(rawMat[i]?.[j], 0) : num(rawMat[rSym]?.[cSym], 0);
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
      const raw = await api("/api/settings");
      const s = raw?.settings || raw || {};
      state.settings = s;
      if ($("#s-risk") && s.risk_per_trade_pct !== undefined) $("#s-risk").value = s.risk_per_trade_pct;
      if ($("#s-maxp") && s.max_position_pct !== undefined) $("#s-maxp").value = s.max_position_pct;
      if ($("#s-maxo") && s.max_open_positions !== undefined) $("#s-maxo").value = s.max_open_positions;
      if ($("#s-atr") && s.atr_stop_multiplier !== undefined) $("#s-atr").value = s.atr_stop_multiplier;
      if (state.activeReport) renderPlanAndSizing(state.activeReport, state.activeRegime);
    } catch {
      /* optional on boot */
    }
  }

  async function saveSettings() {
    const payload = {
      risk_per_trade_pct: Number($("#s-risk")?.value || 1.5),
      max_position_pct: Number($("#s-maxp")?.value || 15),
      max_open_positions: Number($("#s-maxo")?.value || 8),
      atr_stop_multiplier: Number($("#s-atr")?.value || 2.0)
    };
    try {
      const res = await api("/api/settings", { method: "PUT", body: JSON.stringify(payload) });
      state.settings = res?.settings || res;
      toast("Risk ayarları kaydedildi", "success");
    } catch (err) {
      toast(`Ayarlar kaydedilemedi: ${err.message}`, "error");
    }
  }

  /* -------------------- Autonomous Evolution (v6.3) -------------------- */

  function renderEvolutionStatus(data) {
    if (!data) return;
    const ch = data.active_champion || {};
    const gh = data.github_bridge || {};
    const ideas = data.all_ideas || data.pending_ideas || [];

    const verEl = $("#evo-ver");
    if (verEl) verEl.textContent = `Genom v${ch.genome_version || "6.3.0"}`;

    const ghEl = $("#evo-gh-badge");
    if (ghEl) {
      if (gh.configured) {
        ghEl.textContent = `AI Kod Hattı: Bağlı (${gh.repo})`;
        ghEl.classList.add("ok");
      } else {
        ghEl.textContent = "AI Kod Hattı: Pasif (Render'da GITHUB_PAT + GITHUB_REPO gerekir)";
        ghEl.classList.remove("ok");
      }
    }

    const sumEl = $("#evo-summary");
    if (sumEl) {
      const atr = num(ch.atr_stop_multiplier, 2.0).toFixed(2);
      const buy = Math.round(num(ch.buy_threshold, 42));
      const trl = num(ch.trailing_stop_pct, 4.0).toFixed(1);
      const fit = num(ch.fitness_score, 0).toFixed(1);
      const ret = num(ch.return_pct, 0);
      const sh = num(ch.sharpe_ratio, 0).toFixed(2);
      sumEl.textContent =
        `Şampiyon Parametreler: ATR Stop ${atr}x · AL Eşiği ${buy}p · İzleyen Stop %${trl} | ` +
        `Fitness ${fit} · Getiri ${ret >= 0 ? "+" : ""}${ret.toFixed(1)}% · Sharpe ${sh}`;
    }

    const listEl = $("#evo-ideas-list");
    if (listEl) {
      if (!ideas.length) {
        listEl.innerHTML = `<div class="muted">Fikir kuyruğu boş. Yukarıdan veya Telegram'dan <code>/fikir</code> ile yeni geliştirme önerisi ekleyebilirsin.</div>`;
      } else {
        listEl.innerHTML = ideas.slice(0, 8).map((it) => {
          const st = String(it.status || "PENDING").toUpperCase();
          const prTag = it.pr_number ? ` · PR #${it.pr_number}` : "";
          return `<div class="idea-row">
            <span><strong>#${esc(it.id)}</strong> ${esc(it.idea_text)}</span>
            <span class="mini-tag mono">${esc(st)}${esc(prTag)}</span>
          </div>`;
        }).join("");
      }
    }
  }

  async function loadEvolutionStatus() {
    try {
      const data = await api("/api/evolution/status");
      renderEvolutionStatus(data);
    } catch {
      /* optional on boot */
    }
  }

  async function runStrategyEvolution() {
    const btn = $("#btn-evo-strategy");
    const sumEl = $("#evo-summary");
    if (btn) btn.disabled = true;
    if (sumEl) sumEl.textContent = "🧬 Şampiyon vs. Aday backtest turnuvası çalışıyor (6 lider BIST hissesi)…";
    try {
      const res = await api("/api/evolution/run-strategy?period=1y&apply_winner=true", { method: "POST" });
      toast(res.summary_tr || "Strateji evrimi tamamlandı", res.promoted ? "success" : "info");
      await loadEvolutionStatus();
      await loadSettings();
    } catch (err) {
      toast(`Evrim hatası: ${err.message}`, "error");
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  async function submitEvolutionIdea() {
    const inp = $("#evo-idea-inp");
    const txt = inp?.value?.trim() || "";
    if (txt.length < 4) {
      toast("Lütfen en az 4 karakterlik bir geliştirme fikri yazın", "error");
      return;
    }
    const btn = $("#btn-evo-idea");
    if (btn) btn.disabled = true;
    try {
      const res = await api("/api/evolution/ideas", {
        method: "POST",
        body: JSON.stringify({ idea_text: txt, chat_id: state.chatId, source: "WEB" })
      });
      if (inp) inp.value = "";
      toast(`💡 Fikir #${res?.idea?.id || ""} otonom geliştirme kuyruğuna eklendi!`, "success");
      await loadEvolutionStatus();
    } catch (err) {
      toast(`Fikir eklenemedi: ${err.message}`, "error");
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  async function triggerCodeEvolution() {
    const btn = $("#btn-evo-code");
    const ideaTxt = $("#evo-idea-inp")?.value?.trim() || "";
    if (btn) btn.disabled = true;
    try {
      const res = await api("/api/evolution/trigger-code-evolve", {
        method: "POST",
        body: JSON.stringify({ idea_text: ideaTxt, auto_merge: true })
      });
      toast(res.message_tr || "AI sürüm hattı tetiklendi", res.triggered ? "success" : "info");
    } catch (err) {
      toast(`AI sürüm hattı hatası: ${err.message}`, "error");
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  /* -------------------- Event Wiring -------------------- */

  function bindEvents() {
    mqDesktop.addEventListener("change", (e) => {
      state.isDesktop = e.matches;
      renderStockList(true);
    });

    const debouncedResize = debounce(() => {
      if (state.view === "analyze" && state.activeCandles.length) drawRsiMiniChart();
      if (state.view === "tools" && state.btLastEquity) redrawBacktestCharts();
    }, 120);
    window.addEventListener("resize", debouncedResize);

    document.addEventListener("visibilitychange", () => {
      if (document.hidden) {
        clearTimeout(state.liveTimer);
        stopMarketSse();
      } else {
        runLivePollCycle();
        scheduleLivePolling();
      }
    });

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

    $("#btn-live-toggle")?.addEventListener("click", () => {
      state.liveEnabled = !state.liveEnabled;
      localStorage.setItem("bistq_live", state.liveEnabled ? "1" : "0");
      updateLivePill();
      if (state.liveEnabled) {
        toast("Canlı akış açıldı (15 sn otomatik güncelleme aktif)", "success");
        runLivePollCycle();
        scheduleLivePolling();
      } else {
        clearTimeout(state.liveTimer);
        stopMarketSse();
        toast("Canlı akış duraklatıldı", "info");
      }
    });

    $("#theme-toggle")?.addEventListener("click", () => {
      applyTheme(state.theme === "dark" ? "light" : "dark");
    });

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

    $("#btn-toggle-filters")?.addEventListener("click", () => {
      state.filtersOpen = !state.filtersOpen;
      setVisible($("#filter-drawer"), state.filtersOpen);
    });
    $("#btn-refresh")?.addEventListener("click", () => loadMarketData(true, false));

    $$("[data-qf]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.qf = btn.dataset.qf || "ALL";
        $$("[data-qf]").forEach((b) => b.classList.toggle("active", b === btn));
        applyFiltersAndRender(true);
      });
    });

    $("#hl-tabs")?.addEventListener("click", (e) => {
      const tab = e.target.closest("[data-hl]");
      if (!tab) return;
      state.hlTab = tab.dataset.hl || "BUY";
      $$("#hl-tabs .hl-tab").forEach((b) => b.classList.toggle("active", b === tab));
      renderHighlights();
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
      setTimeout(updateNoteBadges, 100);
    });
    $("#btn-clear-filters")?.addEventListener("click", clearAllFilters);
    $("#btn-sync-cat")?.addEventListener("click", async () => {
      try {
        toast("BIST sembol kataloğu güncelleniyor...", "info");
        await api("/api/universe/sync", { method: "POST" });
        await loadMarketData(true, false);
      } catch (err) {
        toast(`Katalog hatası: ${err.message}`, "error");
      }
    });

    $("#hl-strip")?.addEventListener("click", (e) => {
      const card = e.target.closest("[data-sym]");
      if (card) {
        const sym = card.dataset.sym;
        openAnalyze(sym);
        if ($("#an-note-input")) $("#an-note-input").value = state.favNotes.get(sym) || "";
      }
    });
    $("#stock-list-container")?.addEventListener("click", (e) => {
      const favBtn = e.target.closest("[data-fav-sym]");
      if (favBtn) {
        e.stopPropagation();
        toggleFavorite(favBtn.dataset.favSym);
        return;
      }
      const row = e.target.closest("[data-sym]");
      if (row) {
        const sym = row.dataset.sym;
        openAnalyze(sym);
        if ($("#an-note-input")) $("#an-note-input").value = state.favNotes.get(sym) || "";
      }
    });
    $("#btn-load-more")?.addEventListener("click", () => renderStockList(false));

    // Analyze view events
    $("#btn-an-go")?.addEventListener("click", () => {
      const sym = ($("#an-sym-input")?.value || state.activeSymbol).toUpperCase();
      loadAnalysis(sym, state.activeTf, false);
      if ($("#an-note-input")) $("#an-note-input").value = state.favNotes.get(sym) || "";
    });
    $("#an-sym-input")?.addEventListener("keydown", (e) => {
      if (e.key === "Enter") loadAnalysis($("#an-sym-input").value, state.activeTf, false);
    });
    $("#btn-an-fav")?.addEventListener("click", () => toggleFavorite(state.activeSymbol));
    $("#btn-save-note")?.addEventListener("click", async () => {
      const sym = state.activeSymbol;
      const note = $("#an-note-input")?.value?.trim() || "";
      try {
        await api("/api/favorites/notes", {
          method: "POST",
          body: JSON.stringify({ symbol: sym, note, chat_id: state.chatId })
        });
        if (note) state.favNotes.set(sym, note);
        else state.favNotes.delete(sym);
        saveLocalFavNotes();
        toast("Not kaydedildi", "success");
        updateNoteBadges();
      } catch (err) {
        toast(`Hata: ${err.message}`, "error");
      }
    });
    $("#btn-del-note")?.addEventListener("click", async () => {
      const sym = state.activeSymbol;
      try {
        await api(`/api/favorites/notes/${sym}?chat_id=${encodeURIComponent(state.chatId)}`, { method: "DELETE" });
        state.favNotes.delete(sym);
        saveLocalFavNotes();
        if ($("#an-note-input")) $("#an-note-input").value = "";
        toast("Not silindi", "info");
        updateNoteBadges();
      } catch (err) {
        toast(`Hata: ${err.message}`, "error");
      }
    });
    $$(".note-tag").forEach((btn) => {
      btn.addEventListener("click", () => {
        const inp = $("#an-note-input");
        if (inp) {
          const tag = btn.dataset.tag;
          inp.value = inp.value ? inp.value + " " + tag : tag;
        }
      });
    });
    $("#btn-an-alarm-toggle")?.addEventListener("click", () => {
      const box = $("#an-alarm-box");
      if (!box) return;
      const show = box.hidden || box.classList.contains("hidden");
      setVisible(box, show);
      if (show && state.activeReport?.price && $("#an-al-price")) {
        $("#an-al-price").value = (state.activeReport.price * 1.03).toFixed(2);
      }
    });
    $("#an-al-cond")?.addEventListener("change", (e) => {
      const needPx = e.target.value === "PRICE_ABOVE" || e.target.value === "PRICE_BELOW";
      setVisible($("#an-al-price-wrap"), needPx);
    });
    $$("[data-al-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const px = num(state.activeReport?.price, 0);
        const mode = btn.dataset.alPreset;
        if (mode === "up3" && px > 0) {
          $("#an-al-cond").value = "PRICE_ABOVE";
          setVisible($("#an-al-price-wrap"), true);
          $("#an-al-price").value = (px * 1.03).toFixed(2);
        } else if (mode === "dn3" && px > 0) {
          $("#an-al-cond").value = "PRICE_BELOW";
          setVisible($("#an-al-price-wrap"), true);
          $("#an-al-price").value = (px * 0.97).toFixed(2);
        } else if (mode === "buy") {
          $("#an-al-cond").value = "SIGNAL_BUY";
          setVisible($("#an-al-price-wrap"), false);
        }
      });
    });
    $("#btn-an-al-save")?.addEventListener("click", async () => {
      const cond = $("#an-al-cond")?.value || "PRICE_ABOVE";
      const val = $("#an-al-price")?.value;
      const ok = await createAlertFromParams(state.activeSymbol, cond, val, "Analiz Ekranı");
      if (ok) setVisible($("#an-alarm-box"), false);
    });

    $$(".an-tf").forEach((btn) => {
      btn.addEventListener("click", () => {
        loadAnalysis(state.activeSymbol, btn.dataset.tf || "1d", false);
      });
    });
    $$(".tv-ov").forEach((btn) => {
      btn.addEventListener("click", () => {
        const key = btn.dataset.ov;
        if (!key) return;
        state.tvOverlays[key] = !state.tvOverlays[key];
        btn.classList.toggle("active", state.tvOverlays[key]);
        renderAnalyzeCharts();
      });
    });

    $("#cap-pills")?.addEventListener("click", (e) => {
      const pill = e.target.closest(".cap-pill[data-cap]");
      if (!pill) return;
      state.selectedCap = Number(pill.dataset.cap) || 250000;
      localStorage.setItem("bistq_cap", String(state.selectedCap));
      if (state.activeReport) renderPlanAndSizing(state.activeReport, state.activeRegime);
    });
    $("#btn-an-ai")?.addEventListener("click", () => loadAiBrief());
    $("#btn-an-buy")?.addEventListener("click", async () => {
      if (!state.activeReport) return;
      const sz = computePositionSizing(state.activeReport, state.activeRegime);
      const shares = Math.max(1, sz.shares || 1);
      try {
        await api("/api/portfolio/buy", {
          method: "POST",
          body: JSON.stringify({
            symbol: state.activeReport.symbol,
            shares,
            price: Number(sz.entry),
            stop_loss: Number(sz.stop),
            tp1: Number(sz.tp1),
            tp2: Number(sz.tp2),
            note: "WEB_UI",
            chat_id: state.chatId
          })
        });
        toast(`${state.activeReport.symbol} (${shares} lot) sanal portföyüne eklendi`, "success");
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
      setVisible($("#chart-tip"), false);
      drawFallbackCanvasPrice();
    });

    // Portfolio events (per-user chat_id)
    $("#btn-pf-refresh")?.addEventListener("click", async () => {
      try {
        const res = await api(`/api/portfolio/refresh?auto_execute=true&chat_id=${encodeURIComponent(state.chatId)}`, {
          method: "POST"
        });
        const summary = res?.summary || res;
        state.portfolio = summary;
        renderPortfolio(summary);
        loadPortfolioDoctor();
        if (Array.isArray(res?.events) && res.events.length) {
          res.events.forEach((ev) => toast(ev, "info"));
        } else {
          toast("Portföy canlı fiyatları ve İzleyen Stop / TP kontrolleri güncellendi", "success");
        }
      } catch (err) {
        toast(`Güncelleme hatası: ${err.message}`, "error");
      }
    });
    $("#btn-pf-doctor")?.addEventListener("click", () => {
      loadPortfolioDoctor();
      toast("🩺 AI Portföy Doktoru yenilendi", "info");
    });
    window.executeSell = async (symbol, price, shares) => {
      if (!window.confirm(`${symbol} için ${shares} lot dengeleme satışı yapılsın mı?`)) return;
      try {
        const res = await api("/api/portfolio/sell", {
          method: "POST",
          body: JSON.stringify({ symbol, price, shares, reason: "REBALANCE", chat_id: state.chatId })
        });
        state.portfolio = res;
        renderPortfolio(res);
        loadPortfolioDoctor();
        toast(`${symbol} dengeleme satışı başarılı`, "success");
      } catch (err) {
        toast(`Hata: ${err.message}`, "error");
      }
    };
    $("#btn-pf-reset")?.addEventListener("click", async () => {
      if (!window.confirm("Sanal portföy sıfırlansın mı?")) return;
      try {
        const res = await api("/api/portfolio/reset", {
          method: "POST",
          body: JSON.stringify({ initial_capital: 250000, chat_id: state.chatId })
        });
        state.portfolio = res;
        renderPortfolio(res);
        loadPortfolioDoctor();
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
          const px = Number(sellBtn.dataset.sellPx || 0);
          const res = await api("/api/portfolio/sell", {
            method: "POST",
            body: JSON.stringify({
              symbol: sellBtn.dataset.sellSym,
              price: px > 0 ? px : 1,
              shares: Number(sellBtn.dataset.sellSh || 0) || undefined,
              reason: "MANUAL_SELL",
              chat_id: state.chatId
            })
          });
          state.portfolio = res;
          renderPortfolio(res);
          loadPortfolioDoctor();
          toast(`${sellBtn.dataset.sellSym} satışı gerçekleştirildi`, "success");
        } catch (err) {
          toast(`Satış hatası: ${err.message}`, "error");
        }
      }
    });

    // Tools events
    $$(".tool-tab").forEach((b) => b.addEventListener("click", () => switchTool(b.dataset.tool)));
    $$(".bt-mode").forEach((b) => b.addEventListener("click", () => switchBtMode(b.dataset.bt)));

    // Catalysts Radar events (v6.2)
    $("#btn-cat-refresh")?.addEventListener("click", () => loadCatalystsRadar(true));
    $("#cat-subtabs")?.addEventListener("click", (e) => {
      const tab = e.target.closest("[data-cat]");
      if (!tab) return;
      state.catTab = tab.dataset.cat || "dividends";
      renderCatalystsTab();
    });
    $("#cat-list")?.addEventListener("click", (e) => {
      const row = e.target.closest("[data-open-sym]");
      if (row) openAnalyze(row.dataset.openSym);
    });

    // Custom Screener & Signal Scorecard events (v5.0)
    $("#btn-cs-run")?.addEventListener("click", runCustomScreener);
    $("#cs-query")?.addEventListener("keydown", (e) => {
      if (e.key === "Enter") runCustomScreener();
    });
    $$("[data-cs-preset]").forEach((btn) => {
      btn.addEventListener("click", () => applyCustomPreset(btn.dataset.csPreset));
    });
    $("#cs-results")?.addEventListener("click", (e) => {
      const row = e.target.closest("[data-open-sym]");
      if (row) openAnalyze(row.dataset.openSym);
    });
    $("#btn-sc-refresh")?.addEventListener("click", loadScorecard);
    $("#sc-list")?.addEventListener("click", (e) => {
      const row = e.target.closest("[data-open-sym]");
      if (row) openAnalyze(row.dataset.openSym);
    });
    $("#btn-pwa-install")?.addEventListener("click", async () => {
      if (!state.pwaPrompt) return;
      try {
        state.pwaPrompt.prompt();
        const choice = await state.pwaPrompt.userChoice;
        if (choice?.outcome === "accepted") {
          toast("📲 BIST Quant ana ekrana eklendi!", "success");
          setVisible($("#btn-pwa-install"), false);
        }
      } catch {
        /* ignore */
      } finally {
        state.pwaPrompt = null;
      }
    });

    const onSectorPick = (e) => {
      const card = e.target.closest("[data-sec]");
      if (!card) return;
      state.fSector = card.dataset.sec;
      if ($("#f-sector")) $("#f-sector").value = state.fSector;
      state.filtersOpen = true;
      setVisible($("#filter-drawer"), true);
      switchView("market");
      applyFiltersAndRender(true);
    };
    $("#rotation-list")?.addEventListener("click", onSectorPick);
    $("#sector-grid")?.addEventListener("click", onSectorPick);
    $("#sector-heatmap")?.addEventListener("click", onSectorPick);

    // Alerts tab events
    $("#al-cond")?.addEventListener("change", (e) => {
      const needPx = e.target.value === "PRICE_ABOVE" || e.target.value === "PRICE_BELOW";
      setVisible($("#al-price-wrap"), needPx);
    });
    $("#btn-al-create")?.addEventListener("click", async () => {
      const ok = await createAlertFromParams(
        $("#al-sym")?.value,
        $("#al-cond")?.value || "PRICE_ABOVE",
        $("#al-price")?.value,
        $("#al-note")?.value || ""
      );
      if (ok && $("#al-note")) $("#al-note").value = "";
    });
    $("#btn-al-check")?.addEventListener("click", async () => {
      const btn = $("#btn-al-check");
      if (btn) btn.disabled = true;
      try {
        const res = await api("/api/alerts/check?send_telegram=true", { method: "POST" });
        await loadAlerts();
        if (res.triggered_count > 0) {
          toast(`🔔 ${res.triggered_count} alarm tetiklendi ve Telegram'a iletildi!`, "success");
        } else {
          toast(`${res.checked_count} hisse kontrol edildi; henüz tetiklenen alarm yok`, "info");
        }
      } catch (err) {
        toast(`Kontrol hatası: ${err.message}`, "error");
      } finally {
        if (btn) btn.disabled = false;
      }
    });
    $("#alerts-list")?.addEventListener("click", async (e) => {
      const openBtn = e.target.closest("[data-open-sym]");
      if (openBtn) {
        openAnalyze(openBtn.dataset.openSym);
        return;
      }
      const delBtn = e.target.closest("[data-del-alert]");
      if (delBtn) {
        try {
          await api(`/api/alerts/${delBtn.dataset.delAlert}?chat_id=${encodeURIComponent(state.chatId)}`, {
            method: "DELETE"
          });
          toast("Alarm silindi", "info");
          await loadAlerts();
        } catch (err) {
          toast(`Silme hatası: ${err.message}`, "error");
        }
      }
    });

    $("#btn-run-bt")?.addEventListener("click", () => runSingleBacktest());
    $("#btn-run-pbt")?.addEventListener("click", runPortfolioBacktest);
    $("#btn-run-wf")?.addEventListener("click", runWalkForward);
    $("#btn-corr")?.addEventListener("click", runCorrelation);
    $("#btn-save-set")?.addEventListener("click", saveSettings);
    $("#btn-sub-save")?.addEventListener("click", saveSubscriptions);
    $("#btn-evo-strategy")?.addEventListener("click", runStrategyEvolution);
    $("#btn-evo-code")?.addEventListener("click", triggerCodeEvolution);
    $("#btn-evo-idea")?.addEventListener("click", submitEvolutionIdea);
    $("#evo-idea-inp")?.addEventListener("keydown", (e) => {
      if (e.key === "Enter") submitEvolutionIdea();
    });
    $("#btn-alpha-load")?.addEventListener("click", () => loadAlphaPicks(state.alphaOpen));
    $("#btn-alpha-close")?.addEventListener("click", () => setAlphaExpanded(false));
    $("#alpha-list")?.addEventListener("click", (e) => {
      const card = e.target.closest("[data-open-sym]");
      if (card) openAnalyze(card.dataset.openSym);
    });

    $("#btn-eod-now")?.addEventListener("click", async () => {
      try {
        const res = await api("/api/report/eod?universe=bist30");
        if ($("#tg-out")) $("#tg-out").innerHTML = safeTelegramHtml(res.telegram_html || res.report || res.text || JSON.stringify(res, null, 2));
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
        const raw = res.reply_html || res.reply || res.text || res.output || res.message || JSON.stringify(res, null, 2);
        $("#tg-out").innerHTML = safeTelegramHtml(raw);
      } catch (err) {
        $("#tg-out").textContent = `Hata: ${err.message}`;
      }
    });
  }

  /* -------------------- Bootstrap -------------------- */

  async function refreshViopHedge() {
    const card = $("#viop-hedge-card");
    if (!card) return;
    try {
      const data = await api(`/api/risk/viop-hedge?chat_id=${state.chatId}`);
      if (data && data.required_contracts > 0) {
        card.classList.remove("hidden");
        $("#viop-beta-val").textContent = `Beta: ${data.portfolio_beta}`;
        $("#viop-summary").textContent = data.summary_tr;
        $("#viop-rec-contracts").textContent = `${data.required_contracts} Kontrat`;
        $("#viop-rec-margin").textContent = fmtMoney(data.margin_required_try);
        const btn = $("#btn-viop-apply");
        btn.onclick = async () => {
          if (!confirm(`${data.required_contracts} kontrat VIOP short pozisyonu açılacak. Onaylıyor musunuz?`)) return;
          try {
            await api("/api/portfolio/viop-short", { method: "POST", body: JSON.stringify({ symbol: "XU0301!", contracts: data.required_contracts, price: data.viop_price, chat_id: state.chatId }) });
            toast("VIOP Korunma pozisyonu açıldı", "success");
            refreshViopHedge();
          } catch (err) { toast(err.message, "error"); }
        };
      } else { card.classList.add("hidden"); }
    } catch (err) { console.error("VIOP Hedge error:", err); }
  }

  /* -------------------- EPIC-13: Institutional Execution & Market Impact Simulator -------------------- */

  let _lastExecReport = null;
  let _execPaperAlgo = "VWAP";

  function setExecPaperAlgo(mode) {
    const m = ["INSTANT", "TWAP", "VWAP"].includes(String(mode).toUpperCase()) ? String(mode).toUpperCase() : "VWAP";
    _execPaperAlgo = m;
    const sel = $("#exec-algo");
    if (sel && sel.value !== m) sel.value = m;
    $$(".exec-algo-pill").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.execMode === m);
    });
    const btnPaper = $("#btn-exec-to-paper");
    if (btnPaper) {
      const lbl = m === "INSTANT" ? "Piyasa" : m;
      btnPaper.textContent = `Sanal Portföye Uygula (${lbl})`;
    }
  }

  function renderExecUShapeChart(items, isSliceData = false, algoMode = "VWAP") {
    const svg = $("#exec-u-chart");
    const tip = $("#exec-slice-tooltip");
    if (!svg || !Array.isArray(items) || !items.length) return;
    const W = 600, H = 175, padL = 34, padR = 14, padT = 16, padB = 30;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const n = items.length;
    const volVals = items.map((d) => Number(isSliceData ? (d.volume_fraction || 0) * 100 : (d.volume_pct || 0)));
    const shVals = items.map((d) => Number(isSliceData ? (d.share_fraction || 0) * 100 : (d.volume_pct || 0)));
    const maxY = Math.max(8, ...volVals, ...shVals) * 1.18;
    const step = plotW / Math.max(1, n);
    const barW = Math.max(8, Math.min(34, step * 0.62));
    let out = "";
    [0, 0.5, 1].forEach((frac) => {
      const y = (padT + plotH * (1 - frac)).toFixed(1);
      const lbl = (maxY * frac).toFixed(0) + "%";
      out += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="rgba(148,163,184,0.18)" stroke-dasharray="3 3"/>`;
      out += `<text x="${padL - 5}" y="${Number(y) + 3}" text-anchor="end" font-size="9" fill="rgba(148,163,184,0.85)">${lbl}</text>`;
    });
    const linePts = [];
    items.forEach((d, idx) => {
      const cx = padL + step * idx + step / 2;
      const vPct = volVals[idx];
      const sPct = shVals[idx];
      const vy = padT + plotH * (1 - vPct / maxY);
      linePts.push(`${cx.toFixed(1)},${vy.toFixed(1)}`);
      const bh = Math.max(2, (sPct / maxY) * plotH);
      const by = padT + plotH - bh;
      const fillColor = algoMode === "VWAP" ? "#10b981" : (algoMode === "TWAP" ? "#38bdf8" : "#f59e0b");
      out += `<rect class="exec-slice-rect" data-idx="${idx}" x="${(cx - barW / 2).toFixed(1)}" y="${by.toFixed(1)}" width="${barW.toFixed(1)}" height="${bh.toFixed(1)}" rx="3" fill="${fillColor}" fill-opacity="0.78"/>`;
      const showLbl = n <= 12 || idx % 2 === 0 || idx === n - 1;
      if (showLbl) {
        out += `<text x="${cx.toFixed(1)}" y="${H - 10}" text-anchor="middle" font-size="9" fill="rgba(148,163,184,0.9)">${esc(d.time_label || "")}</text>`;
      }
    });
    if (linePts.length > 1) {
      out += `<polyline fill="none" stroke="#f8fafc" stroke-opacity="0.75" stroke-width="1.8" points="${linePts.join(" ")}"/>`;
      items.forEach((d, idx) => {
        const [px, py] = linePts[idx].split(",");
        out += `<circle cx="${px}" cy="${py}" r="2.6" fill="#f8fafc"/>`;
      });
    }
    svg.innerHTML = out;
    $$(".exec-slice-rect", svg).forEach((el) => {
      const showTip = () => {
        const d = items[Number(el.dataset.idx)];
        if (!d || !tip) return;
        if (isSliceData) {
          tip.textContent = `${d.time_label} · ${fmtInt(d.shares)} lot · Pay: %${fmtNum((d.share_fraction || 0) * 100, 1)} · Likidite: %${fmtNum((d.volume_fraction || 0) * 100, 1)} · Katılım: %${fmtNum(d.local_participation_pct, 2)} · Geçici: ${fmtNum(d.slice_temp_impact_bps, 2)} bps · ₺${fmtNum(d.slice_price, 2)}`;
        } else {
          tip.textContent = `${d.time_label} · BIST Hacim Payı: %${fmtNum(d.volume_pct, 2)} · Kümülatif: %${fmtNum(d.cumulative_pct, 1)} · ${d.intensity_label || ""}`;
        }
      };
      el.addEventListener("mouseenter", showTip);
      el.addEventListener("click", showTip);
    });
  }

  function renderExecImpactReport(data) {
    _lastExecReport = data;
    const srcMap = { live_ohlcv: "Canlı ADV/Vol", demo_ohlcv: "Demo Veri", manual_params: "Manuel Parametre" };
    if ($("#exec-src-badge")) $("#exec-src-badge").textContent = srcMap[data.data_source] || "BIST 10:00-18:00";
    if ($("#exec-kpi-slip")) $("#exec-kpi-slip").textContent = `${fmtNum(data.total_slippage_bps, 2)} bps`;
    if ($("#exec-kpi-cost")) $("#exec-kpi-cost").textContent = `₺${fmtInt(data.total_impact_cost_try)}`;
    if ($("#exec-kpi-save")) $("#exec-kpi-save").textContent = `${fmtNum(data.savings_vs_instant_bps, 1)} bps (₺${fmtInt(data.savings_vs_instant_try)})`;
    if ($("#exec-kpi-part")) $("#exec-kpi-part").textContent = `%${fmtNum(data.participation_rate_pct, 2)}`;
    if ($("#exec-kpi-avgpx")) $("#exec-kpi-avgpx").textContent = `₺${fmtNum(data.avg_execution_price, 2)}`;
    if ($("#exec-kpi-tick")) $("#exec-kpi-tick").textContent = `₺${fmtNum(data.tick_size, 2)}`;
    if ($("#exec-rec-text") && data.recommendation_tr) $("#exec-rec-text").textContent = data.recommendation_tr;
    if ($("#exec-rec-algo")) $("#exec-rec-algo").textContent = data.recommended_algo || data.algo_mode;
    const totBps = Math.max(0.01, Number(data.total_slippage_bps || 0));
    const sp = Number(data.half_spread_bps || 0);
    const tm = Number(data.temporary_impact_bps || 0);
    const pm = Number(data.permanent_impact_bps || 0);
    const dec = data.cost_decomposition_try || {};
    if ($("#exec-brk-total")) $("#exec-brk-total").textContent = `${fmtNum(totBps, 2)} bps`;
    if ($("#exec-seg-spread")) $("#exec-seg-spread").style.width = `${(sp / totBps * 100).toFixed(1)}%`;
    if ($("#exec-seg-temp")) $("#exec-seg-temp").style.width = `${(tm / totBps * 100).toFixed(1)}%`;
    if ($("#exec-seg-perm")) $("#exec-seg-perm").style.width = `${(pm / totBps * 100).toFixed(1)}%`;
    if ($("#exec-leg-spread")) $("#exec-leg-spread").textContent = `${fmtNum(sp, 1)} bps (₺${fmtInt(dec.half_spread || 0)})`;
    if ($("#exec-leg-temp")) $("#exec-leg-temp").textContent = `${fmtNum(tm, 1)} bps (₺${fmtInt(dec.temporary || 0)})`;
    if ($("#exec-leg-perm")) $("#exec-leg-perm").textContent = `${fmtNum(pm, 1)} bps (₺${fmtInt(dec.permanent || 0)})`;
    const cmpWrap = $("#exec-algo-compare");
    if (cmpWrap && data.algo_comparison_bps) {
      const cmpBps = data.algo_comparison_bps;
      const details = data.algo_comparison_details || {};
      const maxBps = Math.max(1, ...Object.values(cmpBps).map((v) => Number(v || 0)));
      const colors = { INSTANT: "#f59e0b", TWAP: "#38bdf8", VWAP: "#10b981" };
      cmpWrap.innerHTML = ["INSTANT", "TWAP", "VWAP"].map((m) => {
        const b = Number(cmpBps[m] || 0);
        const costTry = details[m]?.total_impact_cost_try;
        const w = Math.max(4, (b / maxBps) * 100).toFixed(1);
        const activeTag = m === data.algo_mode ? " ★" : "";
        return `<div class="exec-cmp-row"><strong class="mono">${m}${activeTag}</strong><div class="exec-cmp-track"><div class="exec-cmp-fill" style="width:${w}%;background:${colors[m]}"></div></div><span class="mono">${fmtNum(b, 1)} bps${costTry !== undefined ? ` · ₺${fmtInt(costTry)}` : ""}</span></div>`;
      }).join("");
    }
    if (Array.isArray(data.slices) && data.slices.length > 0) {
      renderExecUShapeChart(data.slices, true, data.algo_mode);
      const tbody = $("#exec-slice-tbody");
      if (tbody) {
        tbody.innerHTML = data.slices.map((s) =>
          `<tr><td>${esc(s.time_label)}</td><td>${fmtInt(s.shares)}</td><td>${fmtNum((s.share_fraction || 0) * 100, 1)}%</td><td>${fmtNum((s.volume_fraction || 0) * 100, 1)}%</td><td>${fmtNum(s.local_participation_pct, 2)}%</td><td>${fmtNum(s.slice_temp_impact_bps, 2)}</td><td>₺${fmtNum(s.slice_price, 2)}</td></tr>`
        ).join("");
      }
    }
    setExecPaperAlgo(data.algo_mode);
  }

  async function loadInitialLiquidityProfile() {
    const slices = Number($("#exec-slices")?.value || 8);
    try {
      const res = await api(`/api/execution/liquidity-profile?num_slices=${slices}`);
      if (res && Array.isArray(res.profile)) {
        renderExecUShapeChart(res.profile, false, $("#exec-algo")?.value || "VWAP");
      }
    } catch (err) { console.error("Liquidity profile error:", err); }
  }

  async function runExecImpactSimulation(silent = false) {
    const sym = ($("#exec-sym")?.value || "THYAO").trim().toUpperCase();
    const side = $("#exec-side")?.value || "BUY";
    const shares = Math.max(1, parseInt($("#exec-shares")?.value || "50000", 10));
    const algoMode = $("#exec-algo")?.value || "VWAP";
    const numSlices = Math.max(2, parseInt($("#exec-slices")?.value || "8", 10));
    const refPxRaw = Number($("#exec-ref-px")?.value);
    const advRaw = Number($("#exec-adv")?.value);
    const volRaw = Number($("#exec-vol")?.value);
    const payload = { symbol: sym, side, shares, algo_mode: algoMode, num_slices: numSlices };
    if (Number.isFinite(refPxRaw) && refPxRaw > 0) payload.reference_price = refPxRaw;
    if (Number.isFinite(advRaw) && advRaw > 0) payload.adv_shares = advRaw;
    if (Number.isFinite(volRaw) && volRaw > 0) payload.daily_volatility = volRaw / 100;
    try {
      const data = await api("/api/execution/simulate-impact", { method: "POST", body: JSON.stringify(payload) });
      renderExecImpactReport(data);
      if (!silent) toast(`${sym} ${algoMode} icra simülasyonu tamamlandı (${fmtNum(data.total_slippage_bps, 1)} bps)`, "success");
    } catch (err) {
      if (!silent) toast(`Simülasyon hatası: ${err.message}`, "error");
    }
  }

  async function sendExecOrderToPaper() {
    if (!_lastExecReport) {
      await runExecImpactSimulation(true);
    }
    if (!_lastExecReport) return;
    const r = _lastExecReport;
    const algo = _execPaperAlgo;
    const slices = algo === "INSTANT" ? 1 : r.num_slices;
    if (!confirm(`${r.symbol} için ${fmtInt(r.total_shares)} adet ${r.side} emri ${algo} (${slices} dilim) modunda sanal portföye gönderilecek. Onaylıyor musunuz?`)) return;
    try {
      const advRaw = Number($("#exec-adv")?.value);
      const volRaw = Number($("#exec-vol")?.value);
      const common = {
        symbol: r.symbol,
        shares: r.total_shares,
        price: r.reference_price,
        chat_id: state.chatId,
        execution_algo: algo,
        num_slices: slices,
        adv_shares: Number.isFinite(advRaw) && advRaw > 0 ? advRaw : r.adv_shares,
        daily_volatility: Number.isFinite(volRaw) && volRaw > 0 ? volRaw / 100 : r.daily_volatility
      };
      if (r.side === "BUY") {
        await api("/api/portfolio/buy", {
          method: "POST",
          body: JSON.stringify({
            ...common,
            stop_loss: +(r.reference_price * 0.94).toFixed(2),
            tp1: +(r.reference_price * 1.10).toFixed(2),
            tp2: +(r.reference_price * 1.18).toFixed(2),
            note: `EXEC_SIM_${algo}`
          })
        });
      } else {
        await api("/api/portfolio/sell", {
          method: "POST",
          body: JSON.stringify({ ...common, reason: `EXEC_SIM_${algo}` })
        });
      }
      toast(`${r.symbol} ${algo} sanal portföy emri uygulandı`, "success");
      refreshViopHedge();
    } catch (err) {
      toast(`Emir hatası: ${err.message}`, "error");
    }
  }

  function initExecImpactSimulator() {
    const card = $("#exec-impact-card");
    if (!card) return;
    $("#btn-exec-sim")?.addEventListener("click", () => runExecImpactSimulation(false));
    $("#exec-slices")?.addEventListener("input", (e) => {
      if ($("#exec-slices-lbl")) $("#exec-slices-lbl").textContent = e.target.value;
      loadInitialLiquidityProfile();
    });
    $("#exec-algo")?.addEventListener("change", (e) => {
      setExecPaperAlgo(e.target.value);
      runExecImpactSimulation(true);
    });
    $("#exec-side")?.addEventListener("change", () => runExecImpactSimulation(true));
    $$(".exec-algo-pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        setExecPaperAlgo(btn.dataset.execMode);
        runExecImpactSimulation(true);
      });
    });
    $("#btn-exec-to-paper")?.addEventListener("click", sendExecOrderToPaper);
    loadInitialLiquidityProfile();
    runExecImpactSimulation(true);
  }

  function renderCalRows(tbody, detailsMap, emptyText) {
    if (!tbody) return;
    const entries = Object.values(detailsMap || {}).filter((d) => d && (Number(d.closed_count) > 0 || Number(d.total_count) > 0));
    if (!entries.length) {
      tbody.innerHTML = `<tr><td colspan="6" style="padding:8px 4px;text-align:center;opacity:.6">${esc(emptyText)}</td></tr>`;
      return;
    }
    entries.sort((a, b) => (Number(b.multiplier) || 1) - (Number(a.multiplier) || 1));
    tbody.innerHTML = entries.slice(0, 8).map((d) => {
      const mult = num(d.multiplier, 1.0);
      const barPct = Math.max(8, Math.min(100, Math.round(((mult - 0.70) / 0.60) * 100)));
      const barColor = mult >= 1.03 ? "#10b981" : mult <= 0.97 ? "#ef4444" : "#64748b";
      const expVal = num(d.expectancy_pct, 0.0);
      const expCls = chgClass(expVal);
      return `
        <tr style="border-bottom:1px solid rgba(148,163,184,.12)">
          <td style="padding:6px 4px;font-weight:600">${esc(d.label_tr || d.setup_type || d.sector || "—")}</td>
          <td class="mono" style="padding:6px 4px">${esc(d.tp_hits ?? 0)}/${esc(d.stops ?? 0)}</td>
          <td class="mono" style="padding:6px 4px">%${fmtNum(d.closed_win_rate_pct ?? 50, 1)}</td>
          <td class="mono ${expCls}" style="padding:6px 4px">${expVal > 0 ? "+" : ""}${fmtNum(expVal, 2)}%</td>
          <td class="mono" style="padding:6px 4px;min-width:78px">
            <div>${fmtNum(mult, 2)}x</div>
            <div style="height:4px;border-radius:99px;background:rgba(148,163,184,.2);overflow:hidden;margin-top:2px"><div style="height:100%;width:${barPct}%;background:${barColor}"></div></div>
          </td>
          <td style="padding:6px 4px;white-space:nowrap">${esc(d.tier_tr || "⚪ Nötr")}</td>
        </tr>
      `;
    }).join("");
  }

  function renderSignalCalibrationCard(data) {
    const sm = data?.summary || {};
    const cal = data?.calibration || {};
    const calSm = cal?.summary || {};
    const active = Boolean(calSm.calibration_active || sm.calibration_active);
    const closedCnt = Number(sm.closed_count ?? calSm.closed_signals ?? 0);
    const tpCnt = Number((sm.tp1_hit_count ?? 0) + (sm.tp2_hit_count ?? 0)) || Number(calSm.tp_hit_count ?? 0);
    const stCnt = Number(sm.stop_hit_count ?? calSm.stop_hit_count ?? 0);
    const badge = $("#sigcal-status-badge");
    if (badge) badge.textContent = active ? `🟢 Aktif · ${closedCnt} kapalı işlem ([0.70x–1.30x])` : "⚪ Isınma · Kapalı TP1/Stop sinyali bekleniyor";
    const note = $("#sigcal-learning-note");
    if (note && data?.learning_summary_tr) note.textContent = data.learning_summary_tr;
    if ($("#sigcal-wr")) $("#sigcal-wr").textContent = closedCnt > 0 ? `%${fmtNum(sm.closed_win_rate_pct ?? 0, 1)}` : "—";
    const expVal = num(sm.expectancy_pct, null);
    const expEl = $("#sigcal-exp");
    if (expEl) {
      expEl.textContent = closedCnt > 0 && expVal !== null ? `${expVal > 0 ? "+" : ""}${fmtNum(expVal, 2)}%` : "—";
      expEl.className = `mono ${expVal !== null && closedCnt > 0 ? chgClass(expVal) : ""}`;
    }
    if ($("#sigcal-pf")) $("#sigcal-pf").textContent = closedCnt > 0 ? `${fmtNum(sm.profit_factor ?? 0, 2)}x` : "—";
    if ($("#sigcal-closed")) $("#sigcal-closed").textContent = `${closedCnt} (${tpCnt}/${stCnt})`;
    renderCalRows($("#sigcal-setup-tbody"), cal.setup_details || {}, "Kapalı kurulum sinyali bulunmuyor.");
    renderCalRows($("#sigcal-sector-tbody"), cal.sector_details || {}, "Kapalı sektör sinyali bulunmuyor.");
  }

  async function loadSignalCalibrationMatrix(silent = true) {
    try {
      const data = await api("/api/signals/scorecard?limit=30");
      renderSignalCalibrationCard(data);
      if (!silent) toast("Sinyal karnesi kalibrasyon matrisi güncellendi", "success");
    } catch (err) {
      if (!silent) toast(`Karne yükleme hatası: ${err.message}`, "error");
    }
  }

  function initSignalCalibrationMatrix() {
    if (!$("#sigcal-card")) return;
    $("#btn-sigcal-refresh")?.addEventListener("click", () => loadSignalCalibrationMatrix(false));
    loadSignalCalibrationMatrix(true);
  }

  let _microPanelEl = null;

  function ensureMicrostructurePanel() {
    if (_microPanelEl && document.body.contains(_microPanelEl)) return _microPanelEl;
    const anchor = $("#sigcal-card");
    if (!anchor || !anchor.parentElement) return null;
    const card = document.createElement("section");
    card.setAttribute("data-panel", "microstructure");
    card.className = anchor.className || "card";
    card.style.marginTop = "12px";
    card.innerHTML = [
      '<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:8px">',
      '  <div>',
      '    <h3 style="margin:0;font-size:14px">📊 Mikro-Yapı (LOB) Derinlik Radarı &amp; Likidite Şokları</h3>',
      '    <div data-ms="subtitle" style="font-size:11px;opacity:.75">L1 / L5 / L10 OBI, VOI, Derinlik Baskı İndeksi &amp; Spread Genişleme</div>',
      '  </div>',
      '  <div style="display:flex;gap:6px;align-items:center">',
      '    <input data-ms="sym-input" type="text" value="THYAO" maxlength="8" style="width:76px;padding:4px 6px;border-radius:6px;border:1px solid rgba(148,163,184,.3);background:transparent;color:inherit;text-transform:uppercase;font-size:12px">',
      '    <button data-ms="refresh-btn" type="button" style="padding:4px 10px;border-radius:6px;border:1px solid rgba(56,189,248,.4);background:rgba(56,189,248,.12);color:inherit;cursor:pointer;font-size:12px">Yenile</button>',
      '  </div>',
      '</div>',
      '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(120px,1fr));gap:8px;margin-bottom:10px">',
      '  <div style="padding:8px;border-radius:8px;background:rgba(148,163,184,.08)"><div style="font-size:10px;opacity:.7">OBI L1 / L5 / L10</div><div data-ms="obi" class="mono" style="font-size:13px;font-weight:700">—</div></div>',
      '  <div style="padding:8px;border-radius:8px;background:rgba(148,163,184,.08)"><div style="font-size:10px;opacity:.7">Derinlik Baskı (DPI)</div><div data-ms="dpi" class="mono" style="font-size:13px;font-weight:700">—</div></div>',
      '  <div style="padding:8px;border-radius:8px;background:rgba(148,163,184,.08)"><div style="font-size:10px;opacity:.7">VOI (Normalize)</div><div data-ms="voi" class="mono" style="font-size:13px;font-weight:700">—</div></div>',
      '  <div style="padding:8px;border-radius:8px;background:rgba(148,163,184,.08)"><div style="font-size:10px;opacity:.7">Spread / Genişleme</div><div data-ms="spread" class="mono" style="font-size:13px;font-weight:700">—</div></div>',
      '  <div style="padding:8px;border-radius:8px;background:rgba(148,163,184,.08)"><div style="font-size:10px;opacity:.7">Mikro-Fiyat</div><div data-ms="mprice" class="mono" style="font-size:13px;font-weight:700">—</div></div>',
      '  <div style="padding:8px;border-radius:8px;background:rgba(148,163,184,.08)"><div style="font-size:10px;opacity:.7">Likidite Şoku</div><div data-ms="shock" style="font-size:12px;font-weight:700">—</div></div>',
      '</div>',
      '<div data-ms="summary" style="font-size:11px;opacity:.85;margin-bottom:8px">Derinlik verisi yükleniyor...</div>',
      '<div style="overflow-x:auto"><table style="width:100%;border-collapse:collapse;font-size:11px"><thead><tr style="opacity:.7;text-align:left"><th style="padding:4px">Sembol</th><th style="padding:4px">Şiddet</th><th style="padding:4px">Yön</th><th style="padding:4px">OBI</th><th style="padding:4px">Spread x</th><th style="padding:4px">Not</th></tr></thead><tbody data-ms="shocks-tbody"><tr><td colspan="6" style="padding:6px;opacity:.6">Yükleniyor...</td></tr></tbody></table></div>'
    ].join("");
    anchor.parentElement.insertBefore(card, anchor.nextSibling);
    _microPanelEl = card;
    return card;
  }

  function renderMicrostructureDepth(data) {
    const panel = ensureMicrostructurePanel();
    if (!panel || !data) return;
    const obiEl = panel.querySelector('[data-ms="obi"]');
    if (obiEl) obiEl.textContent = `${fmtNum(data.obi_l1 ?? 0, 2)} / ${fmtNum(data.obi_l5 ?? 0, 2)} / ${fmtNum(data.obi_l10 ?? 0, 2)}`;
    const dpiEl = panel.querySelector('[data-ms="dpi"]');
    if (dpiEl) dpiEl.textContent = `${fmtNum(data.depth_pressure_index ?? 50, 1)} / 100`;
    const voiEl = panel.querySelector('[data-ms="voi"]');
    if (voiEl) {
      const vn = Number(data.voi_normalized ?? 0);
      voiEl.textContent = `${vn > 0 ? "+" : ""}${fmtNum(vn, 2)}`;
      voiEl.className = `mono ${chgClass(vn)}`;
    }
    const sprEl = panel.querySelector('[data-ms="spread"]');
    if (sprEl) sprEl.textContent = `${fmtNum(data.spread_bps ?? 0, 1)} bps (${fmtNum(data.spread_expansion_ratio ?? 1, 2)}x)`;
    const mpEl = panel.querySelector('[data-ms="mprice"]');
    if (mpEl) mpEl.textContent = `₺${fmtNum(data.micro_price ?? 0, 2)}`;
    const sh = data.liquidity_shock || {};
    const shEl = panel.querySelector('[data-ms="shock"]');
    if (shEl) shEl.textContent = `${sh.severity || "NONE"} · ${sh.direction || "NEUTRAL"}`;
    const sumEl = panel.querySelector('[data-ms="summary"]');
    if (sumEl) sumEl.textContent = `${data.symbol || ""} · ${data.signal_tr || ""} · ${data.summary_tr || ""}`;
  }

  function renderMicrostructureShocks(data) {
    const panel = ensureMicrostructurePanel();
    if (!panel) return;
    const tbody = panel.querySelector('[data-ms="shocks-tbody"]');
    if (!tbody) return;
    const rows = data?.items || [];
    if (!rows.length) {
      tbody.innerHTML = '<tr><td colspan="6" style="padding:6px;opacity:.65">Aktif likidite şoku tespit edilmedi.</td></tr>';
      return;
    }
    tbody.innerHTML = rows.slice(0, 8).map((r) => {
      const obi = Number(r.obi_proxy ?? r.obi_l5 ?? 0);
      return `<tr style="border-top:1px solid rgba(148,163,184,.12)"><td style="padding:4px;font-weight:700">${esc(r.symbol || "")}</td><td style="padding:4px">${esc(r.shock_severity || "LOW")}</td><td style="padding:4px">${esc(r.direction || "NEUTRAL")}</td><td class="mono ${chgClass(obi)}" style="padding:4px">${obi > 0 ? "+" : ""}${fmtNum(obi, 2)}</td><td class="mono" style="padding:4px">${fmtNum(r.spread_expansion_ratio ?? 1, 2)}x</td><td style="padding:4px;opacity:.85">${esc(r.label_tr || "")}</td></tr>`;
    }).join("");
  }

  async function updateMicroMonitor() {
    try {
      const data = await api("/api/microstructure/monitor?limit=5");
      const top = data.items?.[0];
      const el = $("#m-obi-top");
      if (el && top) {
        el.textContent = `OBI: ${top.obi > 0 ? "+" : ""}${top.obi} (${top.symbol})`;
        el.className = `obi-pill mono ${top.obi > 0.4 ? "pos" : (top.obi < -0.4 ? "neg" : "")}`;
      }
    } catch(e) {}
  }

  async function loadSentimentRadar(silent = true) {
    const card = $("#sentiment-radar-card");
    if (!card) return;
    try {
      const data = await api("/api/sentiment/divergences?min_strength=20.0");
      const mktBadge = $("#sentiment-mkt-badge");
      const bullDivEl = $("#st-bull-divs");
      const bearTrapEl = $("#st-bear-traps");
      const tbody = $("#sentiment-divergence-tbody");
      const mktIdx = Number(data.market_sentiment_index ?? 0);
      if (mktBadge) {
        mktBadge.textContent = `Endeks: ${mktIdx > 0 ? "+" : ""}${fmtNum(mktIdx, 1)}`;
        mktBadge.className = `regime-pill mono ${mktIdx > 15 ? "pos" : (mktIdx < -15 ? "neg" : "")}`;
      }
      const bulls = data.bullish_divergences || [];
      const bears = data.bearish_euphoria_traps || [];
      if (bullDivEl) bullDivEl.textContent = `${bulls.length} hisse`;
      if (bearTrapEl) bearTrapEl.textContent = `${bears.length} hisse`;
      const combined = [...bulls, ...bears];
      if (tbody) {
        if (!combined.length) {
          tbody.innerHTML = '<tr><td colspan="6" style="padding:8px;text-align:center;opacity:.65">Sapma tespit edilmedi; piyasa ve algı dengeli.</td></tr>';
        } else {
          tbody.innerHTML = combined.slice(0, 15).map(row => {
            const isBull = row.divergence_type === "BULLISH_DIVERGENCE";
            const sc = Number(row.sentiment_score ?? 0);
            const chg = Number(row.price_chg_pct ?? 0);
            const badgeCls = isBull ? "pos" : "neg";
            return `<tr style="border-top:1px solid rgba(148,163,184,.12)"><td style="padding:4px;font-weight:700">${esc(row.symbol)}</td><td class="mono ${chgClass(chg)}" style="padding:4px">${chg > 0 ? "+" : ""}${fmtNum(chg, 2)}%</td><td style="padding:4px"><span class="mono ${badgeCls}" style="font-weight:600">${esc(row.divergence_label_tr || "Sapma")}</span></td><td class="mono ${chgClass(sc)}" style="padding:4px">${sc > 0 ? "+" : ""}${fmtNum(sc, 0)}</td><td class="mono" style="padding:4px">${fmtNum(row.buzz_volume ?? 50, 0)} / ${fmtNum(row.retail_fomo_score ?? 0, 0)}</td><td style="padding:4px;opacity:.85;font-size:10.5px">${esc((row.signals || [])[0] || "")}</td></tr>`;
          }).join("");
        }
      }
      if (!silent) toast("Duyarlılık & sapma radarı güncellendi", "success");
    } catch(err) {
      if (!silent) toast(`Duyarlılık hatası: ${err.message}`, "error");
    }
  }

  function initSentimentRadar() {
    const btn = $("#btn-refresh-sentiment");
    btn?.addEventListener("click", () => loadSentimentRadar(false));
    loadSentimentRadar(true);
  }

  async function loadBrinsonAttribution(silent = true) {
    const sumEl = $("#brinson-summary");
    const tbody = $("#brinson-tbody");
    if (!sumEl || !tbody) return;
    try {
      const res = await api("/api/analytics/brinson-attribution?universe=bist30&period=1y");
      const b = res.brinson || {};
      const alloc = Number(b.allocation_effect_pct ?? 0);
      const sel = Number(b.selection_effect_pct ?? 0);
      const inter = Number(b.interaction_effect_pct ?? 0);
      const exc = Number(b.total_excess_return_pct ?? 0);
      sumEl.innerHTML = `Artık Getiri: <strong class="${chgClass(exc)}">${fmtPct(exc)}</strong> · Tahsis: <span class="${chgClass(alloc)}">${fmtPct(alloc)}</span> · Seçim: <span class="${chgClass(sel)}">${fmtPct(sel)}</span> · Etkileşim: <span class="${chgClass(inter)}">${fmtPct(inter)}</span>`;
      const rows = Array.isArray(b.sectors) ? b.sectors : [];
      if (!rows.length) {
        tbody.innerHTML = '<tr><td colspan="7" style="padding:8px;text-align:center;opacity:.6">Sektör atıf verisi bulunamadı.</td></tr>';
      } else {
        tbody.innerHTML = rows.map((r) => `
          <tr style="border-top:1px solid rgba(148,163,184,.12)">
            <td style="padding:4px;font-weight:600">${esc(r.sector)}</td>
            <td class="mono" style="padding:4px">${fmtNum(r.portfolio_weight_pct, 1)}% / ${fmtNum(r.benchmark_weight_pct, 1)}%</td>
            <td class="mono" style="padding:4px">${fmtNum(r.portfolio_return_pct, 1)}% / ${fmtNum(r.benchmark_return_pct, 1)}%</td>
            <td class="mono ${chgClass(r.allocation_effect_pct)}" style="padding:4px">${fmtPct(r.allocation_effect_pct)}</td>
            <td class="mono ${chgClass(r.selection_effect_pct)}" style="padding:4px">${fmtPct(r.selection_effect_pct)}</td>
            <td class="mono ${chgClass(r.interaction_effect_pct)}" style="padding:4px">${fmtPct(r.interaction_effect_pct)}</td>
            <td class="mono ${chgClass(r.total_effect_pct)}" style="padding:4px;font-weight:700">${fmtPct(r.total_effect_pct)}</td>
          </tr>`).join("");
      }
      if (!silent) toast("Brinson-Fachler atıf tablosu güncellendi", "success");
    } catch (err) {
      if (!silent) toast(`Brinson hatası: ${err.message}`, "error");
    }
  }

  function renderIcDecaySvg(factorsObj, horizons) {
    const keys = ["momentum", "value", "quality", "size", "volatility"];
    const colors = { momentum: "#10b981", value: "#3b82f6", quality: "#a855f7", size: "#f59e0b", volatility: "#ef4444" };
    const W = 320, H = 96, padL = 28, padR = 12, padT = 10, padB = 18;
    const innerW = W - padL - padR, innerH = H - padT - padB;
    let maxAbs = 0.05;
    for (const k of keys) {
      const hs = (factorsObj?.[k] || {}).horizons || {};
      for (const h of horizons) {
        const v = hs[String(h)]?.ic_mean;
        if (v !== null && v !== undefined && Number.isFinite(Number(v))) {
          maxAbs = Math.max(maxAbs, Math.abs(Number(v)));
        }
      }
    }
    const yFor = (val) => padT + ((maxAbs - val) / (2 * maxAbs)) * innerH;
    const xFor = (idx) => padL + (idx / Math.max(1, horizons.length - 1)) * innerW;
    const zeroY = yFor(0);
    const lines = [];
    for (const k of keys) {
      const hs = (factorsObj?.[k] || {}).horizons || {};
      const pts = [];
      horizons.forEach((h, idx) => {
        const v = hs[String(h)]?.ic_mean;
        if (v !== null && v !== undefined && Number.isFinite(Number(v))) {
          pts.push(`${xFor(idx).toFixed(1)},${yFor(Number(v)).toFixed(1)}`);
        }
      });
      if (pts.length >= 2) {
        lines.push(`<polyline fill="none" stroke="${colors[k]}" stroke-width="1.8" points="${pts.join(" ")}" />`);
      }
    }
    const labels = horizons.map((h, idx) => `<text x="${xFor(idx).toFixed(1)}" y="${H - 4}" text-anchor="middle" font-size="9" fill="currentColor" opacity="0.7">T+${h}</text>`).join("");
    return `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:96px;display:block"><line x1="${padL}" y1="${zeroY.toFixed(1)}" x2="${W - padR}" y2="${zeroY.toFixed(1)}" stroke="rgba(148,163,184,.45)" stroke-dasharray="3,3"/>${lines.join("")}${labels}</svg>`;
  }

  async function loadFactorIcDecay(silent = true) {
    const sumEl = $("#ic-decay-summary");
    const chartEl = $("#ic-decay-chart");
    const tbody = $("#ic-decay-tbody");
    if (!sumEl || !tbody) return;
    try {
      const res = await api("/api/ml/factor-ic-decay?universe=bist30&period=2y&step=5");
      const factors = res.factors || {};
      const horizons = Array.isArray(res.horizons) ? res.horizons : [1, 5, 10, 20, 60];
      const best = res.summary?.best_factor_by_abs_ic_ir || "—";
      sumEl.innerHTML = `Evren: ${res.symbols_used || 0} hisse · En güçlü |IC IR|: <strong>${esc(best)}</strong> · Gerçek T+h ileri getiri`;
      if (chartEl) chartEl.innerHTML = renderIcDecaySvg(factors, horizons);
      const names = {
        momentum: "Momentum",
        value: "Değer",
        quality: "Kalite",
        size: "Boyut",
        volatility: "Volatilite"
      };
      const cell = (hObj) => {
        if (!hObj || !hObj.available || hObj.ic_mean === null || hObj.ic_mean === undefined) return '<td class="mono" style="padding:4px;opacity:.45">—</td>';
        const v = Number(hObj.ic_mean);
        const ir = Number(hObj.ic_ir ?? 0);
        return `<td class="mono ${chgClass(v)}" style="padding:4px" title="IC IR: ${fmtNum(ir, 2)} (n=${hObj.n_snapshots})">${v > 0 ? "+" : ""}${fmtNum(v, 3)}</td>`;
      };
      tbody.innerHTML = Object.keys(names).map((k) => {
        const f = factors[k] || {};
        const hs = f.horizons || {};
        const hl = f.half_life_days !== null && f.half_life_days !== undefined ? `${fmtNum(f.half_life_days, 1)}g` : "—";
        return `<tr style="border-top:1px solid rgba(148,163,184,.12)"><td style="padding:4px;font-weight:600">${names[k]}</td>${horizons.map((h) => cell(hs[String(h)])).join("")}<td class="mono" style="padding:4px">${hl}</td></tr>`;
      }).join("");
      if (!silent) toast("Faktör IC Decay analizi güncellendi", "success");
    } catch (err) {
      if (!silent) toast(`IC Decay hatası: ${err.message}`, "error");
    }
  }

  function ensureConvexOptimizerPanel() {
    let panel = document.querySelector('[data-opt="panel"]');
    if (panel) return panel;
    const brinsonBtn = $("#btn-refresh-brinson");
    const anchor = brinsonBtn?.closest(".card, .panel, section") || brinsonBtn?.parentElement?.parentElement || document.querySelector("main") || document.body;
    if (!anchor) return null;
    panel = document.createElement("section");
    panel.setAttribute("data-opt", "panel");
    panel.className = "card";
    panel.style.marginTop = "12px";
    panel.innerHTML = [
      '<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:10px">',
      '<div><strong style="font-size:.95rem">Konveks Portföy Optimizasyonu &amp; Risk Bütçeleme</strong>',
      '<div style="font-size:.72rem;opacity:.7">HRP · Black-Litterman · Min-CVaR · Risk Parity · Ledoit-Wolf / EWMA PSD</div></div>',
      '<div style="display:flex;gap:6px;flex-wrap:wrap">',
      '<button type="button" class="btn btn-sm" data-opt="run-btn">Optimize Et</button>',
      '<button type="button" class="btn btn-sm" data-opt="compare-btn">Karşılaştır</button>',
      '</div></div>',
      '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(120px,1fr));gap:8px;margin-bottom:10px">',
      '<label style="font-size:.72rem;display:flex;flex-direction:column;gap:3px">Yöntem<select data-opt="method" class="inp">',
      '<option value="hrp">HRP (Hiyerarşik)</option>',
      '<option value="black_litterman">Black-Litterman</option>',
      '<option value="min_cvar">Min-CVaR (95%)</option>',
      '<option value="risk_parity">Risk Parity (ERC)</option>',
      '<option value="min_variance">Min Varyans (GMV)</option>',
      '<option value="equal">Eşit Ağırlık (1/N)</option>',
      '</select></label>',
      '<label style="font-size:.72rem;display:flex;flex-direction:column;gap:3px">Kovaryans<select data-opt="cov-method" class="inp">',
      '<option value="ledoit_wolf_ewma">LW + EWMA (PSD)</option>',
      '<option value="ledoit_wolf">Ledoit-Wolf</option>',
      '<option value="ewma">EWMA</option>',
      '<option value="sample">Örneklem</option>',
      '</select></label>',
      '<label style="font-size:.72rem;display:flex;flex-direction:column;gap:3px">Evren<select data-opt="universe" class="inp">',
      '<option value="bist30">BIST 30</option>',
      '<option value="bist100">BIST 100</option>',
      '</select></label>',
      '<label style="font-size:.72rem;display:flex;flex-direction:column;gap:3px">Maks. Hisse (%)<input data-opt="max-weight" type="number" class="inp" value="25" min="5" max="100" step="1"></label>',
      '<label style="font-size:.72rem;display:flex;flex-direction:column;gap:3px">Maks. Sektör (%)<input data-opt="max-sector" type="number" class="inp" value="35" min="10" max="100" step="1"></label>',
      '<label style="font-size:.72rem;display:flex;flex-direction:column;gap:3px">Nakit (%)<input data-opt="cash" type="number" class="inp" value="0" min="0" max="90" step="1"></label>',
      '</div>',
      '<div data-opt="diag" style="font-size:.73rem;padding:6px 8px;border-radius:8px;background:rgba(148,163,184,.08);margin-bottom:8px">Matris teşhisi bekleniyor...</div>',
      '<div data-opt="metrics" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(100px,1fr));gap:6px;margin-bottom:10px"></div>',
      '<div style="overflow-x:auto"><table style="width:100%;border-collapse:collapse;font-size:.74rem">',
      '<thead><tr style="opacity:.7;text-align:left;border-bottom:1px solid rgba(148,163,184,.2)">',
      '<th style="padding:4px">Sembol</th><th style="padding:4px">Sektör</th><th style="padding:4px">Ağırlık %</th>',
      '<th style="padding:4px">Risk Katkısı %</th><th style="padding:4px">Yıllık Vol %</th><th style="padding:4px">Sonsal Getiri %</th>',
      '</tr></thead><tbody data-opt="table-body"><tr><td colspan="6" style="padding:8px;opacity:.6">Veri bekleniyor...</td></tr></tbody></table></div>',
      '<div data-opt="compare-box" style="margin-top:8px;font-size:.72rem"></div>'
    ].join("");
    if (anchor === document.body) {
      document.body.appendChild(panel);
    } else if (anchor.parentNode) {
      anchor.parentNode.insertBefore(panel, anchor.nextSibling);
    } else {
      anchor.appendChild(panel);
    }
    return panel;
  }

  function renderConvexOptimization(rawData, isCompare = false) {
    const panel = ensureConvexOptimizerPanel();
    if (!panel || !rawData) return;
    const diagEl = panel.querySelector('[data-opt="diag"]');
    const metEl = panel.querySelector('[data-opt="metrics"]');
    const tbody = panel.querySelector('[data-opt="table-body"]');
    const cmpEl = panel.querySelector('[data-opt="compare-box"]');
    const payload = rawData.comparison || rawData.result || rawData.optimization || rawData;
    if (isCompare && payload.methods) {
      const rows = Object.entries(payload.methods).map(([key, r]) => {
        const m = r || {};
        return `<tr style="border-top:1px solid rgba(148,163,184,.12)"><td style="padding:4px;font-weight:600">${esc(m.method_label_tr || key)}</td><td class="mono" style="padding:4px">${fmtPct(m.expected_return_annual_pct)}</td><td class="mono" style="padding:4px">${fmtNum(m.portfolio_vol_annual_pct, 2)}%</td><td class="mono" style="padding:4px">${fmtNum(m.sharpe_estimate, 2)}</td><td class="mono" style="padding:4px">${fmtNum(m.cvar_95_daily_pct, 2)}%</td><td class="mono" style="padding:4px">${fmtNum(m.diversification_ratio, 2)}</td></tr>`;
      }).join("");
      if (cmpEl) {
        cmpEl.innerHTML = `<div style="margin-bottom:4px;opacity:.8">En düşük CVaR: <strong>${esc(payload.best_min_cvar || "-")}</strong> · En düşük Vol: <strong>${esc(payload.best_min_vol || "-")}</strong></div><div style="overflow-x:auto"><table style="width:100%;border-collapse:collapse;font-size:.72rem"><thead><tr style="opacity:.7;text-align:left;border-bottom:1px solid rgba(148,163,184,.2)"><th style="padding:4px">Yöntem</th><th style="padding:4px">Beklenen</th><th style="padding:4px">Vol</th><th style="padding:4px">Sharpe</th><th style="padding:4px">CVaR 95%</th><th style="padding:4px">Çeşitlendirme</th></tr></thead><tbody>${rows}</tbody></table></div>`;
      }
      return;
    }
    const cov = payload.matrix_diagnostics || payload.covariance_meta || {};
    if (diagEl) {
      const psdTxt = cov.is_psd === false ? "PSD Dışı" : "PSD Geçerli";
      diagEl.innerHTML = `<strong>${esc(psdTxt)}</strong> · Yöntem: ${esc(cov.method || "-")} · Koşul Sayısı: <span class="mono">${fmtNum(cov.condition_number, 2)}</span> · Shrinkage: <span class="mono">${fmtNum(cov.shrinkage_intensity, 3)}</span> · EWMA: <span class="mono">${fmtInt(cov.ewma_span)}</span>${cov.health_label_tr ? " · " + esc(cov.health_label_tr) : ""}`;
    }
    if (metEl) {
      const kpis = [
        ["Yıllık Getiri", fmtPct(payload.expected_return_annual_pct)],
        ["Yıllık Vol", payload.portfolio_vol_annual_pct !== undefined ? `${fmtNum(payload.portfolio_vol_annual_pct, 2)}%` : "—"],
        ["Sharpe", fmtNum(payload.sharpe_estimate, 2)],
        ["CVaR %95", payload.cvar_95_daily_pct !== undefined ? `${fmtNum(payload.cvar_95_daily_pct, 2)}%` : "—"],
        ["Çeşitlendirme", fmtNum(payload.diversification_ratio, 2)],
        ["Efektif N (Risk)", fmtNum(payload.effective_n_risk, 2)],
        ["Devir", payload.turnover_one_way_pct !== undefined ? `${fmtNum(payload.turnover_one_way_pct, 2)}%` : "—"],
        ["Nakit", payload.cash_weight_pct !== undefined ? `${fmtNum(payload.cash_weight_pct, 1)}%` : "—"]
      ];
      metEl.innerHTML = kpis.map(([lbl, val]) => `<div style="padding:6px 8px;border-radius:8px;background:rgba(148,163,184,.06)"><div style="font-size:.66rem;opacity:.68">${esc(lbl)}</div><div class="mono" style="font-size:.82rem;font-weight:600">${esc(val)}</div></div>`).join("");
    }
    if (tbody) {
      const allocs = Array.isArray(payload.allocations) ? payload.allocations : [];
      if (!allocs.length) {
        tbody.innerHTML = '<tr><td colspan="6" style="padding:8px;opacity:.6">Ağırlık tahsisi bulunamadı.</td></tr>';
      } else {
        tbody.innerHTML = allocs.map((a) => {
          const wPct = num(a.weight_pct, 0);
          const rcPct = num(a.risk_contribution_pct, 0);
          return `<tr style="border-top:1px solid rgba(148,163,184,.12)"><td style="padding:4px;font-weight:600">${esc(a.symbol)}</td><td style="padding:4px;opacity:.8">${esc(a.sector || "Diğer")}</td><td class="mono" style="padding:4px">${fmtNum(wPct, 2)}%</td><td class="mono" style="padding:4px">${fmtNum(rcPct, 2)}%</td><td class="mono" style="padding:4px">${fmtNum(a.annual_vol_pct, 2)}%</td><td class="mono ${chgClass(a.posterior_return_pct)}" style="padding:4px">${a.posterior_return_pct !== null && a.posterior_return_pct !== undefined ? fmtPct(a.posterior_return_pct) : "—"}</td></tr>`;
        }).join("");
      }
    }
  }

  async function loadConvexOptimization(isCompare = false, silent = true) {
    const panel = ensureConvexOptimizerPanel();
    if (!panel) return;
    const method = isCompare ? "compare" : (panel.querySelector('[data-opt="method"]')?.value || "hrp");
    const covMethod = panel.querySelector('[data-opt="cov-method"]')?.value || "ledoit_wolf_ewma";
    const universe = panel.querySelector('[data-opt="universe"]')?.value || "bist30";
    const maxW = Math.max(0.05, Math.min(1.0, (num(panel.querySelector('[data-opt="max-weight"]')?.value, 25)) / 100));
    const maxSec = Math.max(0.10, Math.min(1.0, (num(panel.querySelector('[data-opt="max-sector"]')?.value, 35)) / 100));
    const cashPct = Math.max(0.0, Math.min(0.95, (num(panel.querySelector('[data-opt="cash"]')?.value, 0)) / 100));
    try {
      const resp = await fetch("/api/portfolio/optimize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          universe,
          period: "1y",
          method,
          cov_method: covMethod,
          max_weight: maxW,
          max_sector_weight: maxSec,
          target_cash_pct: cashPct,
          demo: false
        })
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      renderConvexOptimization(data, isCompare);
      if (!silent) toast(isCompare ? "Optimizasyon yöntemleri karşılaştırıldı" : "Konveks portföy optimizasyonu güncellendi", "success");
    } catch (err) {
      if (!silent) toast(`Optimizasyon hatası: ${err.message}`, "error");
    }
  }

  function initConvexOptimizer() {
    const panel = ensureConvexOptimizerPanel();
    if (!panel) return;
    panel.querySelector('[data-opt="run-btn"]')?.addEventListener("click", () => loadConvexOptimization(false, false));
    panel.querySelector('[data-opt="compare-btn"]')?.addEventListener("click", () => loadConvexOptimization(true, false));
    loadConvexOptimization(false, true);
  }

  function initAttributionAndIcDecay() {
    $("#btn-refresh-brinson")?.addEventListener("click", () => loadBrinsonAttribution(false));
    $("#btn-refresh-ic-decay")?.addEventListener("click", () => loadFactorIcDecay(false));
    loadBrinsonAttribution(true);
    loadFactorIcDecay(true);
  }

  async function loadMicrostructureRadar(symbolOverride = null, silent = true) {
    const panel = ensureMicrostructurePanel();
    if (!panel) return;
    const inp = panel.querySelector('[data-ms="sym-input"]');
    const sym = String(symbolOverride || inp?.value || state.activeSymbol || "THYAO").toUpperCase().replace(/[^A-Z0-9]/g, "") || "THYAO";
    if (inp) inp.value = sym;
    try {
      const [depth, shocks] = await Promise.all([
        api(`/api/microstructure/depth/${encodeURIComponent(sym)}?levels=10`),
        api("/api/microstructure/shocks?limit=8&min_severity=LOW")
      ]);
      renderMicrostructureDepth(depth);
      renderMicrostructureShocks(shocks);
      if (!silent) toast(`${sym} mikro-yapı derinlik verisi güncellendi`, "success");
    } catch (err) {
      if (!silent) toast(`Mikro-yapı hatası: ${err.message}`, "error");
    }
  }

  function initMicrostructureRadar() {
    const panel = ensureMicrostructurePanel();
    if (!panel) return;
    const btn = panel.querySelector('[data-ms="refresh-btn"]');
    const inp = panel.querySelector('[data-ms="sym-input"]');
    btn?.addEventListener("click", () => loadMicrostructureRadar(inp?.value, false));
    inp?.addEventListener("keydown", (e) => {
      if (e.key === "Enter") loadMicrostructureRadar(inp?.value, false);
    });
    loadMicrostructureRadar(state.activeSymbol || "THYAO", true);
  }

  function renderHoldingNetworkPanel(navData, llData, contData) {
    const sumEl = $("#hn-summary");
    const kpiEl = $("#hn-nav-kpis");
    const tblEl = $("#hn-nav-table");
    const contEl = $("#hn-contagion-box");
    if (!sumEl) return;
    const holdings = Array.isArray(navData?.holdings) ? navData.holdings : [];
    const validH = holdings.filter((h) => h.nav_discount_pct !== null && h.nav_discount_pct !== undefined);
    const bestDisc = validH.length ? validH.reduce((a, b) => (b.nav_discount_pct > a.nav_discount_pct ? b : a), validH[0]) : null;
    const sysIdx = num(contData?.systemic_risk_index, null);
    const edgeCount = num(llData?.summary?.edge_count, 0);
    if (kpiEl) {
      kpiEl.innerHTML = [
        `<div class="kpi-card"><span class="kpi-lbl">Kapsanan Holding</span><strong class="kpi-val mono">${fmtInt(validH.length)} / ${fmtInt(holdings.length)}</strong></div>`,
        `<div class="kpi-card"><span class="kpi-lbl">En Yüksek İskonto</span><strong class="kpi-val mono">${bestDisc ? `${esc(bestDisc.symbol)} %${fmtNum(bestDisc.nav_discount_pct, 1)}` : "—"}</strong></div>`,
        `<div class="kpi-card"><span class="kpi-lbl">Lead-Lag Bağlantı</span><strong class="kpi-val mono">${fmtInt(edgeCount)}</strong></div>`,
        `<div class="kpi-card"><span class="kpi-lbl">Sistemik Risk</span><strong class="kpi-val mono">${sysIdx !== null ? `${fmtNum(sysIdx, 1)}/100` : "—"}</strong></div>`
      ].join("");
    }
    if (tblEl) {
      if (!holdings.length) {
        tblEl.innerHTML = `<div class="card-sub">Holding NAV verisi bulunamadı.</div>`;
      } else {
        const rows = holdings.slice(0, 9).map((h) => {
          const disc = h.nav_discount_pct !== null && h.nav_discount_pct !== undefined ? `%${fmtNum(h.nav_discount_pct, 1)}` : "Veri yok";
          const z = h.nav_discount_zscore !== null && h.nav_discount_zscore !== undefined ? fmtNum(h.nav_discount_zscore, 2) : "—";
          const cov = h.coverage_pct !== null && h.coverage_pct !== undefined ? `%${fmtNum(h.coverage_pct, 0)}` : "—";
          return `<tr><td class="mono"><strong>${esc(h.symbol)}</strong></td><td class="mono">${disc}</td><td class="mono">${z}</td><td class="mono">${cov}</td><td>${esc(h.signal_tr || "—")}</td></tr>`;
        }).join("");
        tblEl.innerHTML = `<div style="overflow-x:auto"><table class="mini-table" style="width:100%;font-size:12px"><thead><tr><th>Holding</th><th>NAV İsk.</th><th>Z-Skor</th><th>Kapsam</th><th>Durum</th></tr></thead><tbody>${rows}</tbody></table></div>`;
      }
    }
    if (contEl) {
      const sim = contData?.shock_simulation || null;
      if (sim && Array.isArray(sim.impacted_nodes) && sim.impacted_nodes.length) {
        const topImp = sim.impacted_nodes.slice(0, 4).map((n) => `${n.symbol}: -%${fmtNum(Math.abs(n.loss_pct), 1)}`).join(" · ");
        contEl.textContent = `Şok (${sim.origin_symbol} ${fmtNum(sim.shock_pct, 1)}%) → DebtRank: ${fmtNum(sim.debtrank_score_pct, 1)} · Etki: ${topImp}`;
      } else {
        contEl.textContent = "Sistemik bulaşma simülasyonu için şok kaynağı seçin.";
      }
    }
    sumEl.textContent = `Veri kaynağı: ${navData?.source || "—"} · Sıfır uydurma veri kuralı aktif.`;
  }

  async function loadHoldingNetworkPanel(silent = true) {
    const card = $("#holding-network-card");
    if (!card) return;
    const shockSym = $("#hn-shock-sym")?.value || "KCHOL";
    const shockPct = Number($("#hn-shock-pct")?.value || -10);
    try {
      const [navData, llData, contData] = await Promise.all([
        api("/api/analytics/holding-nav"),
        api("/api/analytics/lead-lag?max_lag=2"),
        api(`/api/analytics/contagion?shock_symbol=${encodeURIComponent(shockSym)}&shock_pct=${encodeURIComponent(String(shockPct))}`)
      ]);
      renderHoldingNetworkPanel(navData, llData, contData);
      if (!silent) toast("Holding NAV ve ağ bulaşma analizi güncellendi", "success");
    } catch (err) {
      const sumEl = $("#hn-summary");
      if (sumEl) sumEl.textContent = `Holding NAV yükleme hatası: ${err.message}`;
      if (!silent) toast(`Holding ağ hatası: ${err.message}`, "error");
    }
  }

  function initHoldingNetworkPanel() {
    const btn = $("#btn-refresh-holding-nav");
    if (!btn) return;
    btn.addEventListener("click", () => loadHoldingNetworkPanel(false));
    $("#hn-shock-sym")?.addEventListener("change", () => loadHoldingNetworkPanel(true));
    loadHoldingNetworkPanel(true);
  }

  function init() {
    const tg = initTelegram();
    const hdrVer = $("#hdr-ver");
    if (hdrVer) hdrVer.textContent = "v7.54";
    const tgScheme = tg?.initData ? tg?.colorScheme : null;
    const savedTheme = localStorage.getItem("bistq_theme") || tgScheme || "dark";
    applyTheme(savedTheme);
    applyCurrency(state.ccy);
    setVisible($("#filter-drawer"), false);
    setVisible($("#q-clear"), false);
    setVisible($("#q-suggest"), false);
    setVisible($("#an-alarm-box"), false);
    setAlphaExpanded(false);
    switchBtMode("single");
    bindEvents();
    initPwa();
    syncWatchlistFromServer();
    loadAlerts();
    loadSystemHealth();
    loadSubscriptions();
    loadEvolutionStatus();
    updateMicroMonitor();
    setInterval(() => updateMicroMonitor(), 30000);
    loadLocalFavNotes();
    refreshViopHedge();
    initExecImpactSimulator();
    initSignalCalibrationMatrix();
    initMicrostructureRadar();
    initSentimentRadar();
    initAttributionAndIcDecay();
    initConvexOptimizer();
    initHoldingNetworkPanel();

    const cached = readMarketCache();
    if (cached) {
      hydrateMarketData(cached.data);
      updateNoteBadges();
      loadMarketData(false, true);
    } else {
      loadMarketData(false, true);
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
