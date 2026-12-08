# BIST Quant v3.5 — %100 Ücretsiz 7/24 Çalıştırma Rehberi

Bu rehberle bilgisayarınız kapalıyken bile hem **Telegram komut botunuz (`@bistsinyal65bot`) + 649 hisseli Web Terminali** 7/24 açık kalır hem de **GitHub Actions** hafta içi otomatik seans taramaları ve 18:15 TRT gün sonu raporu gönderir.

---

## Adım 1 — Projeyi Kendi GitHub Deponuza Yükleyin
> `.gitignore` dosyası `.env` ve `.db` dosyalarını otomatik hariç tutar; token bilginiz GitHub'a **asla** yüklenmez.

```bash
cd bist_signal_bot
git init
git add .
git commit -m "BIST Quant v3.5 - 649 BIST + 7/24 Bulut ve GitHub Actions"
git branch -M main
git remote add origin https://github.com/<KULLANICI_ADINIZ>/bist-quant-bot.git
git push -u origin main
```

---

## Adım 2 — Ücretsiz GitHub Actions (Otomatik Seans Radarı & 18:15 Raporu)

Projedeki [.github/workflows/bist_signals_cron.yml](.github/workflows/bist_signals_cron.yml) iş akışı hafta içi her gün:
- **10:15, 12:30, 15:00, 17:30 TRT** → 649 BIST Seans İçi Radarı (`AL` & `⚡ TEPKİ AL`)
- **18:15 TRT** → Gün Sonu Tam Raporu

gönderir. Aktifleştirmek için:
1. GitHub deponuzda **Settings → Secrets and variables → Actions → New repository secret** yolunu açın.
2. Şu 2 gizli anahtarı ekleyin:
   - `TELEGRAM_BOT_TOKEN` → BotFather'dan aldığınız token
   - `TELEGRAM_CHAT_ID` → Chat ID bilginiz
3. **Actions** sekmesine gidip **"BIST Quant 649 Otomatik Sinyal & 18:15 Gün Sonu Raporu"** → **Run workflow** ile hemen test edin.

---

## Adım 3 — Ücretsiz Render.com (7/24 Komut Botu + Telefondan Açılan Web Terminali)

Projedeki [render.yaml](render.yaml) dosyası **Render.com** üzerinde tek tıkla kurulum yapar ve uygulama açıldığında **Telegram Webhook** adresini (`https://<uygulamaniz>.onrender.com/api/webhooks/telegram`) otomatik kaydeder:

1. [render.com](https://render.com) üzerinde ücretsiz hesap açıp GitHub hesabınızı bağlayın.
2. **New + → Blueprint** seçin ve GitHub deponuzu gösterin (`render.yaml` otomatik algılanır).
3. Sorulan 2 ortam değişkenini girin:
   - `TELEGRAM_BOT_TOKEN`
   - `TELEGRAM_CHAT_ID`
4. **Apply** butonuna basın. 2–3 dakika içinde kurulum biter:
   - Web Terminaliniz `https://<uygulamaniz>.onrender.com` adresinden telefondan/bilgisayardan her yerden açılır.
   - Telegram'da `/tum`, `/rejim`, `/analiz THYAO`, `/portfoy` komutları 7/24 anında çalışır.

### Bonus: Render Free Katmanının Uyumamasını Sağlama (Ücretsiz)
Render Free servisi 15 dakika trafik gelmezse uykuya geçer. Bunu önlemek için:
1. [uptimerobot.com](https://uptimerobot.com) (ücretsiz) hesabı açın.
2. **Add New Monitor → HTTP(s)** seçip URL olarak `https://<uygulamaniz>.onrender.com/api/health` adresini ve aralığı **5 dakika** yapın.
3. Artık hem Web Paneli hem Telegram komut botunuz **7/24 uyanık ve anlık** çalışır.

---

## Önemli Not: Polling vs Webhook Çakışması
Render.com üzerinde Webhook aktif olduktan sonra bilgisayarınızda ayrıca `python run.py telegram-bot` (polling) çalıştırmayın; Telegram aynı anda sadece Webhook **veya** Polling destekler. Tekrar yerel polling'e dönmek isterseniz Webhook'u silmeniz yeterlidir:
```
https://api.telegram.org/bot<TOKEN>/deleteWebhook
```
