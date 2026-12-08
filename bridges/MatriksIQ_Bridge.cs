// MatriksIQ C# Dinleyici Köprüsü (BIST Quant v3.0)
// Kurulum:
// 1. MatriksIQ içinde yeni bir C# Strateji oluşturun ve bu kodu yapıştırın.
// 2. Python .env dosyasına: MATRIKS_BRIDGE_DIR=C:\BistQuant\bridge_outbox\matriks ekleyin.
// 3. Önce Sanal/Test hesabında doğrulayın!

using System;
using System.IO;
using System.Text.Json;
using Matriks.Data.Symbol;
using Matriks.Engines;
using Matriks.Lean.Algotrader.AlgoBase;
using Matriks.Lean.Algotrader.Models;

namespace Matriks.Lean.Algotrader
{
    public class BistQuantBridgeOrder
    {
        public string symbol { get; set; }
        public string side { get; set; }      // "BUY" veya "SELL"
        public decimal quantity { get; set; }
        public decimal limit_price { get; set; }
        public decimal? stop_loss { get; set; }
        public decimal? tp1 { get; set; }
    }

    public class BistQuantMatriksBridge : MatriksAlgo
    {
        [Parameter(@"C:\BistQuant\bridge_outbox\matriks")]
        public string BridgeFolder;

        [Parameter(true)]
        public bool DryRunMode; // Canlı emir için false yapın

        private string _processedFolder;

        public override void OnInit()
        {
            _processedFolder = Path.Combine(BridgeFolder, "processed");
            Directory.CreateDirectory(BridgeFolder);
            Directory.CreateDirectory(_processedFolder);
            SetTimerInterval(2); // Her 2 saniyede bir yeni emir dosyasını kontrol et
            Debug($"[BIST-QUANT] MatriksIQ köprüsü başlatıldı. Klasör: {BridgeFolder} | DryRun: {DryRunMode}");
        }

        public override void OnTimer()
        {
            var files = Directory.GetFiles(BridgeFolder, "order_*.json");
            foreach (var file in files)
            {
                try
                {
                    var json = File.ReadAllText(file);
                    var ord = JsonSerializer.Deserialize<BistQuantBridgeOrder>(json);
                    if (ord == null || string.IsNullOrWhiteSpace(ord.symbol) || ord.quantity <= 0)
                        continue;

                    if (DryRunMode)
                    {
                        Debug($"[DRY-RUN] {ord.side} {ord.symbol} {ord.quantity} lot @ {ord.limit_price} (SL: {ord.stop_loss}, TP1: {ord.tp1})");
                    }
                    else
                    {
                        if (ord.side == "BUY")
                            SendLimitOrder(ord.symbol, ord.quantity, OrderSide.Buy, ord.limit_price);
                        else if (ord.side == "SELL")
                            SendLimitOrder(ord.symbol, ord.quantity, OrderSide.Sell, ord.limit_price);

                        Debug($"[CANLI EMİR] {ord.side} {ord.symbol} {ord.quantity} lot @ {ord.limit_price}");
                    }

                    var dest = Path.Combine(_processedFolder, Path.GetFileName(file));
                    File.Move(file, dest, true);
                }
                catch (Exception ex)
                {
                    Debug($"[HATA] {Path.GetFileName(file)}: {ex.Message}");
                }
            }
        }
    }
}
