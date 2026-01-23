import argparse
import os
import cv2
import numpy as np
from ultralytics import YOLO

def parse_args():
    p = argparse.ArgumentParser("YOLOv8 – Deteksi Objek Saja (tanpa tracking)")
    p.add_argument("--source", type=str, default="0",
                   help="Sumber input. '0' untuk webcam atau path video.")
    p.add_argument("--weights", type=str, default="yolov8n.pt",
                   help="Weights YOLOv8 (mis. yolov8n.pt / best.pt).")
    p.add_argument("--conf", type=float, default=0.25,
                   help="Confidence threshold.")
    p.add_argument("--iou", type=float, default=0.45,
                   help="IOU threshold NMS.")
    p.add_argument("--imgsz", type=int, default=640,
                   help="Image size inference.")
    p.add_argument("--classes", type=str, default="",
                   help="Filter kelas (nama COCO), koma-separate. Kosong = semua. Contoh: person,car,motorcycle")
    p.add_argument("--show", action="store_true",
                   help="Tampilkan jendela preview.")
    p.add_argument("--save_out", type=str, default="",
                   help="Simpan hasil ke file video MP4 (opsional). Contoh: results/out.mp4")
    p.add_argument("--device", type=str, default="",
                   help="Device ultralytics (''=auto, 'cpu', 'cuda').")
    return p.parse_args()

def is_int_string(s: str) -> bool:
    try:
        int(s); return True
    except ValueError:
        return False

def main():
    args = parse_args()

    # Load model
    model = YOLO(args.weights)
    if args.device:
        model.to(args.device)

    # Filter kelas (berdasarkan model.names)
    name_to_id = {name: idx for idx, name in model.names.items()}
    if args.classes.strip():
        allowed_names = [n.strip() for n in args.classes.split(",") if n.strip()]
        allowed_ids = {name_to_id[n] for n in allowed_names if n in name_to_id}
    else:
        allowed_names = None
        allowed_ids = None  # None = semua

    # Buka sumber
    if is_int_string(args.source):
        cap = cv2.VideoCapture(int(args.source))
    else:
        if not os.path.exists(args.source):
            raise FileNotFoundError(f"Video tidak ditemukan: {args.source}")
        cap = cv2.VideoCapture(args.source)

    if not cap.isOpened():
        raise RuntimeError(f"Gagal membuka source: {args.source}")

    # Siapkan writer jika perlu
    writer = None
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 0
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if args.save_out:
        os.makedirs(os.path.dirname(args.save_out) or ".", exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.save_out, fourcc, fps, (w, h))

    # Loop inferensi
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # Inference
        results = model.predict(
            frame,
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
            verbose=False
        )

        viz = frame.copy()
        if len(results) > 0 and results[0].boxes is not None:
            boxes = results[0].boxes
            xyxy = boxes.xyxy.cpu().numpy() if boxes.xyxy is not None else np.zeros((0,4))
            cls = boxes.cls.cpu().numpy().astype(int) if boxes.cls is not None else np.zeros((0,), dtype=int)
            confs = boxes.conf.cpu().numpy() if boxes.conf is not None else np.zeros((0,), dtype=float)

            for i in range(xyxy.shape[0]):
                cid = int(cls[i])
                if allowed_ids is not None and cid not in allowed_ids:
                    continue

                x1, y1, x2, y2 = xyxy[i].astype(int)
                # Clamp agar aman
                x1 = max(0, min(x1, viz.shape[1]-1))
                y1 = max(0, min(y1, viz.shape[0]-1))
                x2 = max(0, min(x2, viz.shape[1]-1))
                y2 = max(0, min(y2, viz.shape[0]-1))

                label = f"{model.names[cid]} {confs[i]:.2f}"

                # Warna dasar
                color = (0, 180, 255)
                cv2.rectangle(viz, (x1, y1), (x2, y2), color, 2)

                # Background label
                (tw, th), bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(viz, (x1, y1 - th - 8), (x1 + tw + 4, y1), (0, 0, 0), -1)
                cv2.putText(viz, label, (x1 + 2, y1 - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

        # Tulis ke file
        if writer is not None:
            writer.write(viz)

        # Tampilkan
        if args.show:
            cv2.imshow("YOLOv8 – Deteksi Objek", viz)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    if writer is not None:
        writer.release()
        print(f"Hasil tersimpan: {args.save_out}")
    if args.show:
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
w