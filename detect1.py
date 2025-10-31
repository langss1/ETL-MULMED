import argparse
import os
import time
from collections import deque
import math
import cv2
from ultralytics import YOLO

# ------------------------------
# Centroid Tracker Sederhana (pakai kelas logis: class_key)
# ------------------------------
class CentroidTracker:
    def __init__(self, max_dis=50, max_age=30):
        """
        max_dis: jarak maksimum (pixel) untuk mengasosiasikan deteksi ke track lama
        max_age: jumlah frame tanpa update sebelum sebuah track dihapus
        """
        self.next_id = 1
        self.tracks = {}  # id -> dict(centroid=(x,y), class_key, age, counted, stage, history=deque)
        self.max_dis = max_dis
        self.max_age = max_age

    def _distance(self, c1, c2):
        return math.hypot(c1[0]-c2[0], c1[1]-c2[1])

    def update(self, detections):
        """
        detections: list of dicts: {"centroid":(x,y), "class_key":str, "bbox":(x1,y1,x2,y2)}
        Return: dict id -> track dict (centroid,bbox,class_key,history,counted,age,stage)
        """
        # tandai semua track belum diupdate
        for tid in list(self.tracks.keys()):
            self.tracks[tid]["updated"] = False

        # asosiasi greedy nearest per class_key (kelas logis)
        for det in detections:
            c = det["centroid"]
            cls = det["class_key"]  # "motor" atau "car"

            best_tid, best_dist = None, float("inf")
            for tid, tr in self.tracks.items():
                if tr["class_key"] != cls or tr["updated"]:
                    continue
                d = self._distance(c, tr["centroid"])
                if d < best_dist:
                    best_dist = d
                    best_tid = tid

            if best_tid is not None and best_dist <= self.max_dis:
                # update track lama
                tr = self.tracks[best_tid]
                tr["centroid"] = c
                tr["bbox"] = det["bbox"]
                tr["history"].append(c)
                if len(tr["history"]) > 20:
                    tr["history"].popleft()
                tr["updated"] = True
                tr["age"] = 0
            else:
                # buat track baru
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = {
                    "centroid": c,
                    "bbox": det["bbox"],
                    "class_key": cls,   # kelas logis
                    "history": deque([c], maxlen=20),
                    "counted": None,    # 'normal' / 'melanggar' / None
                    "stage": None,      # untuk dua-garis: 'after_first' dst
                    "age": 0,
                    "updated": True,
                }

        # hapus yang tidak terupdate sesuai max_age
        to_del = []
        for tid, tr in self.tracks.items():
            if not tr["updated"]:
                tr["age"] += 1
                if tr["age"] > self.max_age:
                    to_del.append(tid)
        for tid in to_del:
            del self.tracks[tid]

        # keluarkan state ringkas
        return {
            tid: {k: v for k, v in tr.items()
                  if k in ["centroid", "bbox", "class_key", "history", "counted", "age", "stage"]}
            for tid, tr in self.tracks.items()
        }


def parse_args():
    parser = argparse.ArgumentParser(
        description="YOLOv8 + Centroid Tracking untuk hitung arah (normal vs melanggar) dengan opsi dua garis. "
                    "Kelas LOGIS: motor (gabungan person+motorcycle) dan car.")
    parser.add_argument("--source", type=str, default="0",
                        help="Sumber input. '0' untuk webcam, atau path ke file video.")
    parser.add_argument("--weights", type=str, default="yolov8n.pt",
                        help="Path weights YOLOv8 (mis. yolov8n.pt / best.pt).")
    parser.add_argument("--save_out", type=str, default="",
                        help="Path file output video (opsional). Kosongkan untuk auto-save timestamp di folder 'results/'.")
    parser.add_argument("--show", action="store_true", help="Tampilkan jendela preview.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold YOLO.")
    parser.add_argument("--max_dis", type=int, default=60,
                        help="Maks jarak (px) asosiasi centroid ke track.")
    parser.add_argument("--max_age", type=int, default=30,
        help="Maks frame tanpa update sebelum track dihapus.")
    # Pengaturan garis & arah
    parser.add_argument("--axis", choices=["x", "y"], default="x",
                        help="'x' = gerak kiri↔kanan (garis vertikal), 'y' = atas↔bawah (garis horizontal).")
    parser.add_argument("--expected", type=str, default="lr",
                        help="Arah benar: axis='x' → 'lr' (left→right) / 'rl'; axis='y' → 'tb' (top→bottom) / 'bt'.")
    parser.add_argument("--line_pos", type=float, default=0.5,
                        help="Posisi garis ke-1 (0-1). axis='x' → posisi X; axis='y' → posisi Y.")
    parser.add_argument("--line_pos2", type=float, default=None,
                        help="Posisi garis ke-2 (0-1). Jika diisi bersama --line_pos, aktifkan mode dua-garis (koridor).")
    # Filter kelas logis
    parser.add_argument("--classes", type=str, default="motor,car",
                        help="Daftar kelas LOGIS yang dihitung, koma-separate. Pilihan: motor,car. "
                             "Catatan: 'motor' = gabungan deteksi person+motorcycle.")
    return parser.parse_args()


def is_int_string(s: str) -> bool:
    try:
        int(s)
        return True
    except ValueError:
        return False


def main():
    args = parse_args()

    # Load model
    model = YOLO(args.weights)

    # Pemetaan COCO name -> id (dari model)
    name_to_id = {name: idx for idx, name in model.names.items()}

    # Map deteksi COCO ke kelas LOGIS
    def to_logic_class(coco_name: str) -> str:
        if coco_name in ("person", "motorcycle"):
            return "motor"   # pengendara/motor disatukan
        if coco_name == "car":
            return "car"
        return None  # lainnya diabaikan

    # Kelas logis yang diizinkan (dari argumen)
    allowed_logic_names = [n.strip() for n in args.classes.split(",") if n.strip()]
    allowed_logic_set = set(allowed_logic_names)

    # Buka sumber video
    if is_int_string(args.source):
        cap = cv2.VideoCapture(int(args.source))
    else:
        if not os.path.exists(args.source):
            raise FileNotFoundError(f"Video tidak ditemukan: {args.source}")
        cap = cv2.VideoCapture(args.source)

    if not cap.isOpened():
        raise RuntimeError(f"Gagal membuka source: {args.source}")

    # Ambil properti video
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Siapkan path output (auto-save jika kosong)
    if not args.save_out:
        ts = time.strftime("%Y%m%d-%H%M%S")
        args.save_out = os.path.join("results", f"out_{ts}.mp4")

    # Siapkan VideoWriter
    os.makedirs(os.path.dirname(args.save_out) or ".", exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(args.save_out, fourcc, fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Gagal membuka writer untuk: {args.save_out}")

    # --- setelah hitung w,h & line posisi ---
    if args.axis == "x":
        line_x1 = int(w * args.line_pos)
        line_x2 = int(w * args.line_pos2) if args.line_pos2 is not None else None
        if line_x2 is not None and line_x2 == line_x1:
            line_x2 = None
        if line_x2 is not None and line_x2 < line_x1:
            line_x1, line_x2 = line_x2, line_x1  # pastikan x1 < x2
        line_y1 = line_y2 = None
    else:
        line_y1 = int(h * args.line_pos)
        line_y2 = int(h * args.line_pos2) if args.line_pos2 is not None else None
        if line_y2 is not None and line_y2 == line_y1:
            line_y2 = None
        if line_y2 is not None and line_y2 < line_y1:
            line_y1, line_y2 = line_y2, line_y1
        line_x1 = line_x2 = None

    # Counter
    counts_normal = {name: 0 for name in allowed_logic_names}
    counts_melanggar = {name: 0 for name in allowed_logic_names}

    # Tracker
    tracker = CentroidTracker(max_dis=args.max_dis, max_age=args.max_age)

    # Loop
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # Inference (YOLOv8)
        yres = model.predict(frame, conf=args.conf, verbose=False)
        dets = []
        if len(yres) > 0 and yres[0].boxes is not None:
            boxes = yres[0].boxes
            xyxy = boxes.xyxy.cpu().numpy()
            cls = boxes.cls.cpu().numpy()

            for i in range(xyxy.shape[0]):
                cid = int(cls[i])
                coco_name = model.names[cid]
                logic = to_logic_class(coco_name)  # "motor" / "car" / None
                if logic is None or logic not in allowed_logic_set:
                    continue
                x1, y1, x2, y2 = xyxy[i].astype(int)
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                dets.append({"centroid": (cx, cy), "class_key": logic, "bbox": (x1, y1, x2, y2)})

        # Update tracker
        tracks = tracker.update(dets)

        # Cek crossing & arah (satu-garis / dua-garis)
        for tid, tr in tracks.items():
            name = tr["class_key"]  # "motor" atau "car"
            hist = list(tr["history"])
            if len(hist) < 2 or tr.get("counted") is not None:
                continue
            prev = hist[-2]; curr = hist[-1]

            if args.axis == "x":
                if line_x2 is None:
                    # MODE SATU GARIS
                    crossed = (prev[0] < line_x1 <= curr[0]) or (prev[0] > line_x1 >= curr[0])
                    if crossed:
                        direction = "lr" if (curr[0] - prev[0]) > 0 else "rl"
                        if direction == args.expected:
                            counts_normal[name] += 1; tracker.tracks[tid]["counted"] = "normal"
                        else:
                            counts_melanggar[name] += 1; tracker.tracks[tid]["counted"] = "melanggar"
                else:
                    # MODE DUA GARIS (koridor x1..x2)
                    if args.expected == "lr":
                        if prev[0] < line_x1 <= curr[0] and tr["stage"] is None:
                            tracker.tracks[tid]["stage"] = "after_first"
                        if prev[0] < line_x2 <= curr[0] and tr.get("stage") == "after_first":
                            counts_normal[name] += 1; tracker.tracks[tid]["counted"] = "normal"
                        if prev[0] > line_x2 >= curr[0] and tr.get("stage") is None:
                            counts_melanggar[name] += 1; tracker.tracks[tid]["counted"] = "melanggar"
                    elif args.expected == "rl":
                        if prev[0] > line_x2 >= curr[0] and tr["stage"] is None:
                            tracker.tracks[tid]["stage"] = "after_first"
                        if prev[0] > line_x1 >= curr[0] and tr.get("stage") == "after_first":
                            counts_normal[name] += 1; tracker.tracks[tid]["counted"] = "normal"
                        if prev[0] < line_x1 <= curr[0] and tr.get("stage") is None:
                            counts_melanggar[name] += 1; tracker.tracks[tid]["counted"] = "melanggar"

            else:
                if line_y2 is None:
                    crossed = (prev[1] < line_y1 <= curr[1]) or (prev[1] > line_y1 >= curr[1])
                    if crossed:
                        direction = "tb" if (curr[1] - prev[1]) > 0 else "bt"
                        if direction == args.expected:
                            counts_normal[name] += 1; tracker.tracks[tid]["counted"] = "normal"
                        else:
                            counts_melanggar[name] += 1; tracker.tracks[tid]["counted"] = "melanggar"
                else:
                    if args.expected == "tb":
                        if prev[1] < line_y1 <= curr[1] and tr["stage"] is None:
                            tracker.tracks[tid]["stage"] = "after_first"
                        if prev[1] < line_y2 <= curr[1] and tr.get("stage") == "after_first":
                            counts_normal[name] += 1; tracker.tracks[tid]["counted"] = "normal"
                        if prev[1] > line_y2 >= curr[1] and tr.get("stage") is None:
                            counts_melanggar[name] += 1; tracker.tracks[tid]["counted"] = "melanggar"
                    elif args.expected == "bt":
                        if prev[1] > line_y2 >= curr[1] and tr["stage"] is None:
                            tracker.tracks[tid]["stage"] = "after_first"
                        if prev[1] > line_y1 >= curr[1] and tr.get("stage") == "after_first":
                            counts_normal[name] += 1; tracker.tracks[tid]["counted"] = "normal"
                        if prev[1] < line_y1 <= curr[1] and tr.get("stage") is None:
                            counts_melanggar[name] += 1; tracker.tracks[tid]["counted"] = "melanggar"

        # ------------------------------
        # Visualisasi
        # ------------------------------
        viz = frame.copy()

        # Garis virtual
        if args.axis == "x":
            cv2.line(viz, (line_x1, 0), (line_x1, h), (0, 255, 255), 2)
            if line_x2 is not None:
                cv2.line(viz, (line_x2, 0), (line_x2, h), (0, 165, 255), 2)
        else:
            cv2.line(viz, (0, line_y1), (w, line_y1), (0, 255, 255), 2)
            if line_y2 is not None:
                cv2.line(viz, (0, line_y2), (w, line_y2), (0, 165, 255), 2)

        # Bbox, ID, jejak
        for tid, tr in tracks.items():
            x1, y1, x2, y2 = tr["bbox"]
            name = tr["class_key"]  # "motor" / "car"
            # Warna: normal=green, melanggar=red, else=orange
            color = (0, 200, 0) if tr.get("counted") == "normal" else ((0, 0, 200) if tr.get("counted") == "melanggar" else (255, 128, 0))
            cv2.rectangle(viz, (x1, y1), (x2, y2), color, 2)
            cx, cy = tr["centroid"]
            cv2.circle(viz, (cx, cy), 3, color, -1)
            cv2.putText(viz, f"ID {tid} | {name}", (x1, max(0, y1-8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
            pts = list(tr["history"])
            for i in range(1, len(pts)):
                cv2.line(viz, pts[i-1], pts[i], color, 2)

        # Panel counter
        panel_x, panel_y = 10, 10
        panel_w = 320
        panel_h = 24 + 22*len(allowed_logic_names)
        cv2.rectangle(viz, (panel_x-6, panel_y-22),
                      (panel_x+panel_w, panel_y + panel_h), (0, 0, 0), -1)
        cv2.putText(viz, "COUNTS (normal | melanggar)", (panel_x, panel_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        ytxt = panel_y + 20
        for nm in allowed_logic_names:
            cv2.putText(viz, f"{nm:8s}: {counts_normal[nm]:>3} | {counts_melanggar[nm]:>3}",
                        (panel_x, ytxt), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 1, cv2.LINE_AA)
            ytxt += 22

        # Simpan / tampilkan
        writer.write(viz)
        if args.show:
            cv2.imshow("YOLOv8 Centroid Tracking - Arah (dua garis)", viz)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    writer.release()
    if args.show:
        cv2.destroyAllWindows()

    # Rekap di terminal
    print("\n=== Rekapitulasi ===")
    for nm in allowed_logic_names:
        print(f"{nm:8s} | normal: {counts_normal[nm]:>4} | melanggar: {counts_melanggar[nm]:>4}")
    print(f"\n✅ Video tersimpan di: {args.save_out}")


if __name__ == "__main__":
    main()
