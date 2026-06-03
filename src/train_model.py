from ultralytics import YOLO

def main():
    # 1. YOLOv11 nesne tespiti (object detection) modelini yüklüyoruz.
    # Küçük ve hızlı bir başlangıç için 'yolo11n.pt' (nano) veya 'yolo11s.pt' (small) seçebilirsin.
    model = YOLO("yolo11s.pt") 

    # 2. Eğitimi başlatıyoruz
    results = model.train(
        data=r"C:\Users\recep\OneDrive\Masaüstü\NeuraVix Tabela-Şerit\tabela_tespit_yolov11_dataset\dataset.yaml",
        epochs=35,       # Veri setinin büyüklüğüne göre 50-100 arası idealdir
        imgsz=640,          # YOLO standart görsel boyutu
        batch=16,           # Ekran kartı (VRAM) hafifse 8 veya 4 yapabilirsin
        device=0,           # Nvidia ekran kartın varsa '0' (CUDA), yoksa 'cpu' yazabilirsin
        workers=4,          # İşlemci çekirdek kullanımı (Windows'ta hata verirse 0 yap)
        project="Tabela_Tespit_Projesi",
        name="yolov11_deneme_3_epoch35"
    )

if __name__ == '__main__':
    main()