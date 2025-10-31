# train_model.py
from ultralytics import YOLO

# Buat model YOLOv8 baru & latih
model = YOLO('yolov8n.yaml')  # model nano (kecil & cepat)
model.train(data='data.yaml', epochs=10, imgsz=640)

print("✅ Selesai training! Hasil: runs/detect/train/weights/best.pt")
