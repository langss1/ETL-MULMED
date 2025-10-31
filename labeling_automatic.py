# labeling_automatic.py
# Deteksi otomatis objek manusia (class 'person') dan generate label YOLO format

from ultralytics import YOLO
import os
import cv2

# Load model YOLOv8 pre-trained (coco)
model = YOLO('yolov8n.pt')  # model kecil, cepat, cukup untuk labeling

# Path dataset gambar
image_folder = "Manusia_dataset/Manusia"  # sesuaikan jika berbeda
labels_folder = "Manusia_dataset/labels"
os.makedirs(labels_folder, exist_ok=True)

# List file gambar
image_files = [f for f in os.listdir(image_folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

for img_name in image_files:
    img_path = os.path.join(image_folder, img_name)
    results = model(img_path)
    txt_name = os.path.splitext(img_name)[0] + ".txt"
    txt_path = os.path.join(labels_folder, txt_name)
    
    img = cv2.imread(img_path)
    h, w = img.shape[:2]
    lines = []

    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            if cls_id == 0:  # hanya deteksi 'person'
                x1, y1, x2, y2 = box.xyxy[0]
                x_center = ((x1 + x2) / 2) / w
                y_center = ((y1 + y2) / 2) / h
                width = (x2 - x1) / w
                height = (y2 - y1) / h
                lines.append(f"{cls_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")

    # Tulis file label
    with open(txt_path, 'w') as f:
        f.write('\n'.join(lines))

print("✅ Selesai membuat label otomatis!")
