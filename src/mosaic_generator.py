import os
import random
import cv2
import numpy as np
from tqdm import tqdm

def load_all_image_paths(image_dir):
    """Klasördeki tüm geçerli görsel dosya yollarını döndürür."""
    valid_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')
    paths = [
        os.path.join(image_dir, f) 
        for f in os.listdir(image_dir) 
        if f.lower().endswith(valid_extensions)
    ]
    return paths

def cv2_imread_utf8(path):
    """Türkçe karakter içeren yollardan görseli sorunsuz okumak için NumPy köprüsü."""
    try:
        # Dosyayı byte olarak oku ve numpy dizisine çevir
        img_array = np.fromfile(path, dtype=np.uint8)
        # OpenCV ile decode et
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        return img
    except Exception:
        return None

def create_single_mosaic(image_paths, target_size=(640, 640)):
    """Rastgele 4 görsel seçer ve bunlardan 640x640 boyutunda bir mosaic oluşturur."""
    w, h = target_size
    
    chosen_paths = random.sample(image_paths, 4)
    images = []
    
    for path in chosen_paths:
        # GÜNCELLEME: cv2.imread yerine Türkçe karakter uyumlu fonksiyonu çağırıyoruz
        img = cv2_imread_utf8(path)
        if img is None:
            img = np.zeros((h, w, 3), dtype=np.uint8)
        img = cv2.resize(img, target_size)
        images.append(img)
        
    xc = int(random.uniform(w * 0.25, w * 0.75))
    yc = int(random.uniform(h * 0.25, h * 0.75))
    
    mosaic_img = np.zeros((h, w, 3), dtype=np.uint8)
    
    for i, img in enumerate(images):
        if i == 0:
            x1a, y1a, x2a, y2a = 0, 0, xc, yc
            x1b, y1b, x2b, y2b = img.shape[1] - xc, img.shape[0] - yc, img.shape[1], img.shape[0]
        elif i == 1:
            x1a, y1a, x2a, y2a = xc, 0, w, yc
            x1b, y1b, x2b, y2b = 0, img.shape[0] - yc, w - xc, img.shape[0]
        elif i == 2:
            x1a, y1a, x2a, y2a = 0, yc, xc, h
            x1b, y1b, x2b, y2b = img.shape[1] - xc, 0, img.shape[1], h - yc
        elif i == 3:
            x1a, y1a, x2a, y2a = xc, yc, w, h
            x1b, y1b, x2b, y2b = 0, 0, w - xc, h - yc

        mosaic_img[y1a:y2a, x1a:x2a] = img[y1b:y2b, x1b:x2b]
        
    return mosaic_img

def generate_mosaic_dataset(input_dir, output_dir, total_augmented_count=800, target_size=(640, 640)):
    """Başlangıç veri sayısından bağımsız olarak toplamda istenen sayıda mosaic görseli üretir."""
    os.makedirs(output_dir, exist_ok=True)
    image_paths = load_all_image_paths(input_dir)
    
    if len(image_paths) < 4:
        print(f"Hata: Giriş klasöründe ({input_dir}) en az 4 görsel bulunmalıdır!")
        return
        
    print(f"Giriş klasöründe {len(image_paths)} kaynak görsel bulundu.")
    print(f"{total_augmented_count} adet Türkçe karakter uyumlu Mosaic görseli üretiliyor...")
    
    for i in tqdm(range(total_augmented_count), desc="Veri Artırma İlerlemesi"):
        mosaic_result = create_single_mosaic(image_paths, target_size=target_size)
        
        output_filename = f"mosaic_{i+1:03d}.jpg"
        output_path = os.path.join(output_dir, output_filename)
        
        # GÜNCELLEME: cv2.imwrite yerine Türkçe karakter uyumlu kaydetme yöntemi
        is_success, im_buf_arr = cv2.imencode(".jpg", mosaic_result)
        if is_success:
            im_buf_arr.tofile(output_path)
        
    print(f"\nİşlem tamamlandı! 800 adet görsel sorunsuz şekilde '{output_dir}' klasörüne kaydedildi.")

# --- KULLANIM SİMÜLASYONU VE AYARLAR ---
if __name__ == '__main__':
    INPUT_FOLDER = r"C:\Users\recep\OneDrive\Masaüstü\tabela_tespit_datalar_2026\YayaGecidi\train\images"
    OUTPUT_FOLDER = r"C:\Users\recep\OneDrive\Masaüstü\tabela_tespit_datalar_augmented\YayaGecidi\train\images"
    
    generate_mosaic_dataset(INPUT_FOLDER, OUTPUT_FOLDER, total_augmented_count=800, target_size=(640, 640))