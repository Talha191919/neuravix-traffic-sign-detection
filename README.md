# 🚦 Autonomous Vehicle Traffic Sign Detection Pipeline (YOLOv11)

Bu depo, otonom araç sistemleri için geliştirilmiş, uçtan uca bir trafik tabelası tespit (Traffic Sign Detection) boru hattını (pipeline) içermektedir. Proje; ham verilerin işlenmesi, **Mosaic Data Augmentation** tekniği ile veri setinin zenginleştirilmesi, YOLO formatına otomatik dönüştürülmesi ve YOLOv11 mimarisi ile eğitilmesi aşamalarını modüler bir şekilde sunar.

## 📌 Özellikler

* **Özel Veri Artırma (Mosaic Augmentation):** Otonom sürüş senaryolarındaki zorlu şartları (küçük nesneler, kısmi kapanmalar) simüle etmek için özel olarak yazılmış veri artırma betiği.
* **UTF-8 Uyumlu Dosya İşleme:** Türkçe karakter içeren dizin ve dosya yollarında OpenCV'nin çökmesini engelleyen özel NumPy köprüsü entegrasyonu.
* **Otomatik YOLO Veriseti Hazırlama:** Karmaşık klasör yapılarını tarayarak görselleri %80 Eğitim (Train) ve %20 Doğrulama (Validation) olacak şekilde YOLO formatına bölen ve `dataset.yaml` dosyasını otomatik oluşturan otomasyon.
* **Hızlı Eğitim Optimizasyonu:** Ultralytics YOLOv11 modeli kullanılarak CUDA destekli, düşük VRAM'li sistemlerde bile çalışabilecek optimize edilmiş eğitim betiği.

## 🧩 Neden Mosaic Augmentation Kullanıyoruz?

Otonom araçların seyir halindeyken karşılaştığı en büyük zorluklardan biri, uzak mesafedeki veya kısmen kapanmış (occluded) nesnelerin tespitidir. Standart veri artırma yöntemleri (döndürme, kırpma vs.) bu konuda yetersiz kalabilmektedir. 

Bu projede uygulanan **Mosaic Augmentation** tekniği ile:
1.  **Bağlamsal Çeşitlilik (Contextual Variance):** 4 farklı görsel tek bir karede birleştirilir. Bu sayede model, tabelaları sadece alıştığı klasik gökyüzü/yol arka planlarında değil, karmaşık ve öngörülemez arka planlarda da tanımaya zorlanır (arka plan ezberlemesi engellenir).
2.  **Küçük Nesne Tespiti (Small Object Detection):** Görseller küçültülerek birleştirildiği için, model doğal olarak daha küçük pikselli nesneleri (uzaktaki tabelaları) tespit etmede ustalaşır.
3.  **Batch Verimliliği:** Ağa beslenen her bir görsel aslında 4 farklı durum içerdiğinden, modelin her eğitim adımında (epoch) öğrendiği özellik (feature) zenginliği maksimize edilir.

## 🚀 Kurulum ve Kullanım

### 1. Gereksinimler
Projeyi çalıştırmak için gerekli kütüphaneleri yükleyin:
```bash
pip install -r requirements.txt