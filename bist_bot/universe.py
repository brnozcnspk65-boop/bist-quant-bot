"""Complete BIST Equity Universe (ALL ~649 Borsa Istanbul instruments + BIST 30 / BIST 100 / Pazar segments)."""

from __future__ import annotations

import functools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

CATALOG_PATH = Path(__file__).resolve().parent / "data" / "bist_all_symbols.json"


@dataclass(frozen=True)
class StockInfo:
    symbol: str          # Clean BIST ticker, e.g. "THYAO"
    name: str            # Company name
    sector: str          # Turkish sector label
    is_bist30: bool = False
    is_bist100: bool = False
    market_cap: float = 0.0
    rank: int = 999
    submarket: str = "MAIN"             # STARS, MAIN, SUBMARKET, WL, PMTP, BYF
    submarket_tr: str = "Ana Pazar"     # Turkish BIST market segment label
    instrument_type: str = "stock"      # stock or fund

    @property
    def yahoo_symbol(self) -> str:
        if self.symbol.endswith(".IS") or self.symbol.endswith("=X") or self.symbol.startswith("^"):
            return self.symbol
        return f"{self.symbol}.IS"


# Curated BIST 30 reference with Turkish labels
_BIST30_META: dict[str, tuple[str, str]] = {
    "THYAO": ("Türk Hava Yolları", "Havacılık"),
    "ASELS": ("Aselsan", "Savunma & Teknoloji"),
    "GARAN": ("Garanti BBVA", "Bankacılık"),
    "AKBNK": ("Akbank", "Bankacılık"),
    "ISCTR": ("İş Bankası (C)", "Bankacılık"),
    "YKBNK": ("Yapı Kredi Bankası", "Bankacılık"),
    "KCHOL": ("Koç Holding", "Holding"),
    "SAHOL": ("Sabancı Holding", "Holding"),
    "TUPRS": ("Tüpraş", "Enerji & Rafineri"),
    "BIMAS": ("BİM Mağazalar", "Perakende"),
    "EREGL": ("Ereğli Demir Çelik", "Demir Çelik"),
    "FROTO": ("Ford Otosan", "Otomotiv"),
    "TOASO": ("Tofaş Oto Fabrika", "Otomotiv"),
    "TCELL": ("Turkcell", "Telekomünikasyon"),
    "TTKOM": ("Türk Telekom", "Telekomünikasyon"),
    "SISE": ("Şişecam", "Cam & Sanayi"),
    "PGSUS": ("Pegasus Hava Taşımacılığı", "Havacılık"),
    "MGROS": ("Migros Ticaret", "Perakende"),
    "PETKM": ("Petkim Petrokimya", "Kimya & Petrokimya"),
    "SASA": ("Sasa Polyester", "Kimya & Petrokimya"),
    "HEKTS": ("Hektaş Ticaret", "Tarım & Kimya"),
    "ENKAI": ("Enka İnşaat", "İnşaat & Taahhüt"),
    "EKGYO": ("Emlak Konut GYO", "GYO"),
    "TAVHL": ("TAV Havalimanları", "Havacılık"),
    "KRDMD": ("Kardemir (D)", "Demir Çelik"),
    "ASTOR": ("Astor Enerji", "Enerji & Elektrik"),
    "ALARK": ("Alarko Holding", "Holding"),
    "GUBRF": ("Gübre Fabrikaları", "Tarım & Kimya"),
    "ULKER": ("Ülker Bisküvi", "Gıda & İçecek"),
    "AEFES": ("Anadolu Efes", "Gıda & İçecek"),
}

_SECTOR_TR: dict[str, str] = {
    "Finance": "Finans & Bankacılık",
    "Transportation": "Ulaştırma & Havacılık",
    "Electronic Technology": "Savunma & Elektronik",
    "Energy Minerals": "Enerji & Rafineri",
    "Retail Trade": "Perakende",
    "Non-Energy Minerals": "Metal & Madencilik",
    "Consumer Durables": "Otomotiv & Dayanıklı",
    "Communications": "Telekomünikasyon",
    "Producer Manufacturing": "Sanayi & Üretim",
    "Process Industries": "Kimya & Proses",
    "Industrial Services": "İnşaat & Sanayi Hizmet",
    "Utilities": "Elektrik & Altyapı",
    "Consumer Non-Durables": "Gıda & Tüketim",
    "Technology Services": "Yazılım & Teknoloji",
    "Health Services": "Sağlık",
    "Health Technology": "Sağlık Teknolojisi",
    "Commercial Services": "Ticari Hizmetler",
    "Distribution Services": "Dağıtım & Ticaret",
    "Consumer Services": "Turizm & Hizmet",
    "Miscellaneous": "Holding & Çeşitli",
}


def _map_submarket(raw_submarket: str, raw_type: str, symbol: str) -> tuple[str, str]:
    sub = (raw_submarket or "").strip().upper()
    typ = (raw_type or "").strip().lower()
    sym = symbol.strip().upper()
    if sub in ("SPFM", "BYF") or sym == "ALTIN":
        return ("BYF", "BYF & Sertifika")
    if sub == "STARS":
        return ("STARS", "Yıldız Pazar")
    if sub == "MAIN":
        return ("MAIN", "Ana Pazar")
    if sub == "SUBMARKET":
        return ("SUBMARKET", "Alt Pazar")
    if sub == "WL":
        return ("WL", "Yakın İzleme (YİP)")
    if sub == "PMTP":
        return ("PMTP", "PÖİP")
    if typ == "fund":
        return ("BYF", "BYF & Sertifika")
    return ("MAIN", "Ana Pazar")


@functools.lru_cache(maxsize=1)
def _load_all_stocks() -> list[StockInfo]:
    stocks: list[StockInfo] = []
    seen: set[str] = set()

    if CATALOG_PATH.exists():
        try:
            raw = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
            for idx, item in enumerate(raw):
                sym = str(item.get("symbol", "")).strip().upper()
                if not sym or sym in seen:
                    continue
                seen.add(sym)
                is30 = sym in _BIST30_META
                name, sec = _BIST30_META.get(
                    sym,
                    (str(item.get("name", sym)), str(item.get("sector", "Diğer"))),
                )
                rank = int(item.get("rank", idx + 1))
                raw_type = str(item.get("instrument_type", "stock"))
                raw_sub = str(item.get("submarket", "STARS" if is30 else "MAIN"))
                sub_code, sub_tr = _map_submarket(raw_sub, raw_type, sym)
                if item.get("submarket_tr") and sub_code == raw_sub:
                    sub_tr = str(item["submarket_tr"])
                stocks.append(
                    StockInfo(
                        symbol=sym,
                        name=name,
                        sector=sec,
                        is_bist30=is30,
                        is_bist100=is30 or (raw_type != "fund" and rank <= 100),
                        market_cap=float(item.get("market_cap", 0.0)),
                        rank=rank,
                        submarket=sub_code,
                        submarket_tr=sub_tr,
                        instrument_type=raw_type,
                    )
                )
        except Exception:
            pass

    # Guarantee all BIST 30 curated symbols exist even if catalog is absent
    for sym, (name, sec) in _BIST30_META.items():
        if sym not in seen:
            seen.add(sym)
            stocks.append(
                StockInfo(
                    symbol=sym,
                    name=name,
                    sector=sec,
                    is_bist30=True,
                    is_bist100=True,
                    rank=len(stocks) + 1,
                    submarket="STARS",
                    submarket_tr="Yıldız Pazar",
                    instrument_type="stock",
                )
            )

    # Sort BIST 30 first (by market cap / rank), then remaining BIST stocks by rank
    stocks.sort(key=lambda s: (0 if s.is_bist30 else 1, s.rank, s.symbol))
    return stocks


_BIST_STOCKS_CACHE: list[StockInfo] | None = None
_STOCK_MAP_CACHE: dict[str, StockInfo] | None = None


@functools.lru_cache(maxsize=1)
def _get_cached_stock_map_tuple() -> tuple[dict[str, StockInfo], list[StockInfo]]:
    stocks = _load_all_stocks()
    s_map = {s.symbol: s for s in stocks}
    return s_map, stocks


def get_bist_stocks() -> list[StockInfo]:
    """Lazy load and cache BIST stocks catalog with LRU pre-indexing."""
    global _BIST_STOCKS_CACHE
    if _BIST_STOCKS_CACHE is None:
        _, stocks = _get_cached_stock_map_tuple()
        _BIST_STOCKS_CACHE = stocks
    return _BIST_STOCKS_CACHE


def get_stock_map() -> dict[str, StockInfo]:
    """Lazy load and cache BIST stock lookup map."""
    global _STOCK_MAP_CACHE
    if _STOCK_MAP_CACHE is None:
        s_map, _ = _get_cached_stock_map_tuple()
        _STOCK_MAP_CACHE = s_map
    return _STOCK_MAP_CACHE


def __getattr__(name: str) -> Any:
    if name == "BIST_STOCKS":
        return get_bist_stocks()
    if name == "STOCK_MAP":
        return get_stock_map()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def reload_universe() -> int:
    """Reload in-memory BIST catalog from disk."""
    global _BIST_STOCKS_CACHE, _STOCK_MAP_CACHE
    _load_all_stocks.cache_clear()
    _BIST_STOCKS_CACHE = _load_all_stocks()
    _STOCK_MAP_CACHE = {s.symbol: s for s in _BIST_STOCKS_CACHE}
    return len(_BIST_STOCKS_CACHE)


def sync_bist_universe() -> dict[str, Any]:
    """Fetch the complete live list of all listed Borsa Istanbul instruments (stocks, GSYOs, BYFs, ALTIN) and update local catalog."""
    r = httpx.post(
        "https://scanner.tradingview.com/turkey/scan",
        json={
            "filter": [{"left": "exchange", "operation": "equal", "right": "BIST"}],
            "options": {"lang": "tr"},
            "markets": ["turkey"],
            "columns": ["name", "description", "sector", "market_cap_basic", "submarket", "type"],
            "sort": {"sortBy": "market_cap_basic", "sortOrder": "desc"},
            "range": [0, 1500],
        },
        timeout=15.0,
    )
    r.raise_for_status()
    rows = r.json().get("data", [])
    seen: set[str] = set()
    catalog: list[dict[str, Any]] = []
    for item in rows:
        d = item.get("d", [])
        if not d or not d[0]:
            continue
        sym = str(d[0]).strip().upper()
        if sym in seen or not sym.isalnum():
            continue
        seen.add(sym)
        raw_sec = str(d[2] or "")
        raw_sub = str(d[4] or "")
        raw_type = str(d[5] or "stock")
        sub_code, sub_tr = _map_submarket(raw_sub, raw_type, sym)
        sector_tr = _SECTOR_TR.get(raw_sec, raw_sec or "Diğer")
        if sub_code == "BYF" and (not raw_sec or raw_sec == "Miscellaneous"):
            sector_tr = "BYF & Emtia"
        catalog.append(
            {
                "symbol": sym,
                "name": str(d[1] or sym).strip(),
                "sector": sector_tr,
                "market_cap": round(float(d[3]), 0) if d[3] else 0,
                "rank": len(catalog) + 1,
                "submarket": sub_code,
                "submarket_tr": sub_tr,
                "instrument_type": raw_type,
            }
        )
    CATALOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CATALOG_PATH.write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8")
    total = reload_universe()
    return {"synced": True, "total_stocks": total, "path": str(CATALOG_PATH)}


def normalize_symbol(symbol: str) -> str:
    """Return clean uppercase BIST ticker without .IS suffix (preserving FX like USDTRY=X)."""
    s = symbol.strip().upper()
    if s.endswith(".IS"):
        s = s[:-3]
    return s


def to_yahoo_symbol(symbol: str) -> str:
    """Convert clean BIST ticker to Yahoo Finance .IS format (preserving FX/Index symbols)."""
    s = symbol.strip().upper()
    if s.startswith("^") or s.endswith(".IS") or "=" in s:
        return s
    return f"{s}.IS"


def get_stock_info(symbol: str) -> StockInfo:
    """Return metadata for ANY BIST symbol."""
    clean = normalize_symbol(symbol)
    s_map = get_stock_map()
    if clean in s_map:
        return s_map[clean]
    return StockInfo(symbol=clean, name=clean, sector="Diğer", is_bist30=False, is_bist100=False)


def search_stocks(
    query: str = "",
    sector: str = "ALL",
    limit: int = 1000,
    submarket: str = "ALL",
) -> list[StockInfo]:
    """Search across ALL ~649 Borsa Istanbul instruments by symbol, name, sector, or market segment."""
    q = query.strip().lower()
    sub = submarket.strip().upper()
    out: list[StockInfo] = []
    for s in get_bist_stocks():
        if sector != "ALL" and s.sector != sector:
            continue
        if sub != "ALL":
            if sub == "YIP_POIP":
                if s.submarket not in ("WL", "PMTP"):
                    continue
            elif s.submarket != sub:
                continue
        if q and q not in s.symbol.lower() and q not in s.name.lower():
            continue
        out.append(s)
        if len(out) >= limit:
            break
    return out


def get_universe(
    name: str = "bist30",
    offset: int = 0,
    limit: int | None = None,
) -> list[StockInfo]:
    """Return stock list by universe: 'bist30', 'bist100', 'bist_tum' (all ~649), 'quick', market segment, or sector."""
    key = name.strip().lower()
    stocks = get_bist_stocks()
    if key in ("bist30", "xu030", "30"):
        pool = [s for s in stocks if s.is_bist30]
    elif key in ("bist100", "xu100", "100"):
        pool = [s for s in stocks if s.is_bist100][:100]
    elif key in ("bist_tum", "bist500", "all", "tum", "tümü"):
        pool = list(stocks)
    elif key in ("quick", "top10"):
        pool = stocks[:10]
    elif key in ("yildiz", "stars"):
        pool = [s for s in stocks if s.submarket == "STARS"]
    elif key in ("ana", "main"):
        pool = [s for s in stocks if s.submarket == "MAIN"]
    elif key in ("alt", "submarket"):
        pool = [s for s in stocks if s.submarket == "SUBMARKET"]
    elif key in ("yip", "poip", "wl", "pmtp", "yip_poip"):
        pool = [s for s in stocks if s.submarket in ("WL", "PMTP")]
    elif key in ("byf", "etf", "spfm"):
        pool = [s for s in stocks if s.submarket == "BYF"]
    else:
        matched = [s for s in stocks if key in s.sector.lower()]
        pool = matched if matched else [s for s in stocks if s.is_bist30]

    if offset > 0:
        pool = pool[offset:]
    if limit is not None and limit > 0:
        pool = pool[:limit]
    return pool
