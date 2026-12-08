# BIST Quant v3.5 — Kurumsal Seviye Borsa İstanbul (649 Enstrüman) Sinyal, ML, USD & 7/24 Bot Platformu

Borsa İstanbul'da işlem gören **TÜM 649 hisse ve BIST enstrümanını** (Yıldız, Ana, Alt, YİP, PÖİP, BYF & Altın Sertifikası) destekleyen uçtan uca algoritmik analiz, sinyal, backtest, sanal portföy ve 7/24 Telegram bot sistemidir.

### v3.5 Tam Özellik Seti
- **Tüm 649 BIST Enstrümanı Canlı Tarayıcı:** BIST 30, BIST 100, **TÜM BIST (649 enstrüman)**, pazar kırılımı, 34 sektör ısı haritası ve tek tıkla 649 satırlık Excel CSV (`GET /api/screener/all`, `python run.py screener`).
- **USD Bazlı BIST Analizi (`TRY` + `USDTRY=X`):** Hem XU100 hem tekil hisseler için dolar bazlı trend, 1Y USD reel getiri ve **Enflasyon İllüzyonu** tespiti.
- **Çift Strateji Rejim Motoru + Nakit PPF Getirisi:** Boğa piyasasında **5 Bileşenli Trend & RS Motoru**, Ayı/Aşırı Satım dönemlerinde **Mean-Reversion (`⚡ TEPKİ AL`)** alt stratejisi ve boşta bekleyen nakitte **Para Piyasası Fonu (PPF) günlük bileşik faiz** modellemesi.
- **Makine Öğrenmesi (ML) Triple-Barrier Meta-Etiketleme:** `scikit-learn` (`HistGradientBoostingClassifier`) ile TP1'e Stop-Loss'tan önce ulaşma olasılığı (`%0–100`) + OOS Doğruluk / AUC hesabı.
- **60 Günlük Korelasyon Kilidi & 1.000 Simülasyon Monte Carlo Stres Testi:** Yoğunlaşma engelleyici portföy kilidi (`≥ 0.78`) + %95 en kötü drawdown dağılımı.
- **7/24 Ücretsiz Bulut (Render/Koyeb Telegram Webhook) & GitHub Actions Cron:** [DEPLOY_7_24.md](DEPLOY_7_24.md), [render.yaml](render.yaml), [.github/workflows/bist_signals_cron.yml](.github/workflows/bist_signals_cron.yml).
- **KAP Haber Katalizör Tarayıcısı, TradingView Webhook & Hazır C# Köprüleri:** [MatriksIQ_Bridge.cs](bridges/MatriksIQ_Bridge.cs) ve [IdealData_Bridge.cs](bridges/IdealData_Bridge.cs).

---

## Hızlı Kullanım

```bash
pip install -r requirements.txt
cp .env.example .env

# Borsa İstanbul'daki tüm 649 enstrümanı senkronize et ve anında tara
python run.py sync-universe
python run.py screener --market ALL --top 30

# Tek hisse tam v3.5 analiz (TL + USD + ML Meta-Labeling + Tepki MR + KAP + Temel + ATR)
python run.py analyze TUPRS

# Çift strateji + %42 yıllık nakit PPF faizli BIST 30 portföy backtesti + Monte Carlo
python run.py portfolio-backtest --universe bist30 --period 2y --ppf 42

# Tek seferlik 649 BIST Telegram bildirimi (Seans İçi / 18:15 Gün Sonu)
python run.py notify-scan --mode intraday
python run.py notify-scan --mode eod

# Web Panel + 7/24 Telegram Webhook API veya yerel Telegram Polling botu
python run.py serve --port 8000
python run.py telegram-bot
```

> **Yasal Uyarı:** Bu sistem teknik analiz, nicel araştırma ve eğitim amaçlıdır; SPK kapsamında yatırım tavsiyesi değildir.
