// iDeal (IdealData) C# Robot Dinleyici Köprüsü (BIST Quant v3.0)
// Kurulum:
// 1. iDeal -> Sistem Tanımları -> Yeni Robot oluşturun ve bu kodu yapıştırın.
// 2. Python .env dosyasına: IDEAL_BRIDGE_DIR=C:\BistQuant\bridge_outbox\idealdata ekleyin.
// 3. Satır formatı: IMKBH'THYAO;AL;50;310.00;295.00;340.00

string BridgeFolder = @"C:\BistQuant\bridge_outbox\idealdata";
string ProcessedFolder = System.IO.Path.Combine(BridgeFolder, "processed");
bool DryRunMode = true; // Canlı emir için false yapın

if (!System.IO.Directory.Exists(BridgeFolder)) System.IO.Directory.CreateDirectory(BridgeFolder);
if (!System.IO.Directory.Exists(ProcessedFolder)) System.IO.Directory.CreateDirectory(ProcessedFolder);

var files = System.IO.Directory.GetFiles(BridgeFolder, "ideal_*.txt");
foreach (var file in files)
{
    try
    {
        var lines = System.IO.File.ReadAllLines(file);
        foreach (var raw in lines)
        {
            if (string.IsNullOrWhiteSpace(raw)) continue;
            var parts = raw.Split(';');
            if (parts.Length < 4) continue;

            string sembol = parts[0].Trim();           // Ör: IMKBH'THYAO
            string yon = parts[1].Trim().ToUpper();    // "AL" veya "SAT"
            double lot = Convert.ToDouble(parts[2], System.Globalization.CultureInfo.InvariantCulture);
            double fiyat = Convert.ToDouble(parts[3], System.Globalization.CultureInfo.InvariantCulture);

            if (DryRunMode)
            {
                Sistem.Mesaj("[BIST-QUANT DRY-RUN] " + yon + " " + sembol + " " + lot + " lot @ " + fiyat);
            }
            else
            {
                string islem = (yon == "AL") ? "A" : "S";
                Sistem.EmirSembol = sembol;
                Sistem.EmirIslem = islem;
                Sistem.EmirMiktari = lot;
                Sistem.EmirFiyati = fiyat;
                Sistem.EmirSuresi = "GUN";
                Sistem.EmirTipi = "KPY";
                Sistem.EmirGonder();
            }
        }
        var dest = System.IO.Path.Combine(ProcessedFolder, System.IO.Path.GetFileName(file));
        if (System.IO.File.Exists(dest)) System.IO.File.Delete(dest);
        System.IO.File.Move(file, dest);
    }
    catch (Exception ex)
    {
        Sistem.Mesaj("[BIST-QUANT HATA] " + ex.Message);
    }
}
