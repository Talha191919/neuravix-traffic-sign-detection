import os
import shutil
import random
import sys

if sys.platform.startswith('win'):
    import sys
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# --- DOSYA YOLLARI ---
MEGA_DOSYA_PATH = r"C:\Users\recep\OneDrive\Masaüstü\NeuraVix Tabela-Şerit\tabela_tespit_datalar_augmented"
HEDEF_YOLO_PATH = r"C:\Users\recep\OneDrive\Masaüstü\NeuraVix Tabela-Şerit\tabela_tespit_yolov11_dataset"

TRAIN_RATIO = 0.8  # %80 Eğitim, %20 Doğrulama (Validation)

for folder in ['images/train', 'images/val', 'labels/train', 'labels/val']:
    os.makedirs(os.path.join(HEDEF_YOLO_PATH, folder), exist_ok=True)

if not os.path.exists(MEGA_DOSYA_PATH):
    print(f"❌ HATA: Ana klasör bulunamadı! Lütfen yolu kontrol edin:\n{MEGA_DOSYA_PATH}\n")
    sys.exit()

alt_klasorler = sorted([f for f in os.listdir(MEGA_DOSYA_PATH) if os.path.isdir(os.path.join(MEGA_DOSYA_PATH, f))])

class_names = {}
print(f"Toplam {len(alt_klasorler)} adet sınıf/klasör bulundu. Dönüşüm başlıyor...\n")

GECERLI_UZANTILAR = ('.png', '.jpg', '.jpeg', '.bmp', '.webp', '.tif', '.tiff')

for class_idx, klasor_adi in enumerate(alt_klasorler):
    class_names[class_idx] = klasor_adi
    klasor_yolu = os.path.join(MEGA_DOSYA_PATH, klasor_adi)
    
    # --- NOKTA ATIŞI HEDEFLEME ---
    # Kodun hata yapmaması için sınıf klasörünün altındaki olası tüm "images" yollarını tarıyoruz.
    # Hem sınıf/train/images hem sınıf/valid/images hem de direkt sınıf içindeki resimleri yakalar.
    gorseller_bilgisi = []
    
    for root, dirs, files in os.walk(klasor_yolu):
        # Sadece klasör yolunda "images" geçen yerlerdeki resimleri alıyoruz ki 
        # eğer içeride eski etiket (.txt) dosyaları varsa onları resim sanıp listeye eklemesin.
        if "images" in root.lower() or not any("images" in d.lower() for d in os.listdir(klasor_yolu)):
            for f in files:
                if f.lower().endswith(GECERLI_UZANTILAR):
                    gorseller_bilgisi.append((f, os.path.join(root, f)))
    
    # Eğer yukarıdaki filtre katı geldiyse ve liste boş kaldıysa, os.walk ile her şeyi taratıyoruz (Garanti yöntem)
    if not gorseller_bilgisi:
        for root, dirs, files in os.walk(klasor_yolu):
            for f in files:
                if f.lower().endswith(GECERLI_UZANTILAR):
                    gorseller_bilgisi.append((f, os.path.join(root, f)))

    random.seed(42)
    random.shuffle(gorseller_bilgisi)
    
    split_point = int(len(gorseller_bilgisi) * TRAIN_RATIO)
    train_gorseller = gorseller_bilgisi[:split_point]
    val_gorseller = gorseller_bilgisi[split_point:]
    
    def veri_paketle(dosya_listesi, split_type):
        for gorsel_adi, kaynak_gorsel_yolu in dosya_listesi:
            dosya_adi, uzanti = os.path.splitext(gorsel_adi)
            
            # Çakışmaları önlemek adına sınıf ismini dosya başına ekliyoruz
            yeni_dosya_adi = f"{klasor_adi}_{dosya_adi}"
            
            hedef_gorsel_yolu = os.path.join(HEDEF_YOLO_PATH, 'images', split_type, f"{yeni_dosya_adi}{uzanti}")
            hedef_etiket_yolu = os.path.join(HEDEF_YOLO_PATH, 'labels', split_type, f"{yeni_dosya_adi}.txt")
            
            try:
                shutil.copy(kaynak_gorsel_yolu, hedef_gorsel_yolu)
                
                # Resmin tamamını kapsayacak YOLO formatındaki etiket satırı
                yolo_label_line = f"{class_idx} 0.5 0.5 1.0 1.0\n"
                with open(hedef_etiket_yolu, 'w', encoding='utf-8') as f:
                    f.write(yolo_label_line)
            except Exception as e:
                print(f"⚠️ Dosya kopyalanamadı ({gorsel_adi}): {e}")

    veri_paketle(train_gorseller, 'train')
    veri_paketle(val_gorseller, 'val')
    
    print(f"✅ Sınıf {class_idx:02d} | Klasör: {klasor_adi:<25} -> {len(train_gorseller)} Train, {len(val_gorseller)} Val aktarıldı.")

yaml_path = os.path.abspath(HEDEF_YOLO_PATH).replace('\\', '/')

yaml_content = f"""path: {yaml_path}
train: images/train
val: images/val

names:
"""
for idx, name in class_names.items():
    yaml_content += f"  {idx}: {name}\n"

with open(os.path.join(HEDEF_YOLO_PATH, 'dataset.yaml'), 'w', encoding='utf-8') as f:
    f.write(yaml_content)

print(f"\n🎉 İşlem başarıyla tamamlandı! YOLOv11 hazır veri setiniz şurada: {HEDEF_YOLO_PATH}")