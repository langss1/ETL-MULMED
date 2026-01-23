import argparse
import os
import time
import math
import cv2
import numpy as np
from collections import deque
from ultralytics import YOLO
from typing import Dict, List, Optional, Tuple

# =============================================================================
# CONFIGURATION & CONSTANTS
# =============================================================================
DEFAULT_WEIGHTS = os.path.join("assets", "weights", "yolov8n.pt")

# Colors
COLOR_BG_PANEL = (20, 20, 20)       
COLOR_TEXT_PRIMARY = (255, 255, 255)
COLOR_TEXT_SECONDARY = (180, 180, 180)
COLOR_ACCENT = (0, 255, 218)      

COLOR_VIOLATION = (50, 50, 255)     # Red
COLOR_COMPLIANT = (0, 200, 50)      # Green (Patuh)
COLOR_TRACK_MOTOR = (255, 140, 0)   
COLOR_TRACK_CAR = (0, 140, 255)     

FONT = cv2.FONT_HERSHEY_SIMPLEX

# =============================================================================
# UTILITIES
# =============================================================================
def calculate_iou(boxA, boxB):
    # Determine the (x, y)-coordinates of the intersection rectangle
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    # Compute the area of intersection rectangle
    interArea = max(0, xB - xA) * max(0, yB - yA)

    # Compute the area of both the prediction and ground-truth rectangles
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    # Compute the intersection over union by taking the intersection
    # area and dividing it by the sum of prediction + ground-truth
    # areas - the interesection area
    iou = interArea / float(boxAArea + boxBArea - interArea + 1e-6)
    return iou

# =============================================================================
# TRACKING ENGINE
# =============================================================================
class CentroidTracker:
    # Increased max_dis to 250 to handle fast moving vehicles close to camera
    def __init__(self, max_dis: int = 250, max_age: int = 30):
        self.next_id = 1
        self.tracks = {}
        self.max_dis = max_dis
        self.max_age = max_age

    def _distance(self, c1, c2):
        return math.hypot(c1[0] - c2[0], c1[1] - c2[1])

    def update(self, detections: List[Dict]) -> Dict:
        # Reset updated flag
        for tid in self.tracks:
            self.tracks[tid]["updated"] = False

        # Greedy matching
        for det in detections:
            c = det["centroid"]
            cls = det["class_key"]
            box = det["bbox"]
            
            best_tid = None
            best_dist = float("inf")

            for tid, tr in self.tracks.items():
                if tr["class_key"] != cls: continue 
                if tr["updated"]: continue 

                # Distance check
                d = self._distance(c, tr["centroid"])
                
                # Box overlap check (optional helpful heuristic)
                tr_box = tr["bbox"]
                overlap = calculate_iou(box, tr_box) > 0.1

                # Prioritize overlap or close distance
                if d < best_dist:
                    best_dist = d
                    best_tid = tid

            if best_tid is not None and best_dist <= self.max_dis:
                # Update
                self.tracks[best_tid].update({
                    "centroid": c,
                    "bbox": box,
                    "age": 0,
                    "updated": True
                })
                self.tracks[best_tid]["history"].append(c)
            else:
                # New Track
                self.tracks[self.next_id] = {
                    "centroid": c,
                    "bbox": box,
                    "class_key": cls,
                    "history": deque([c], maxlen=60),
                    "status": "detecting",
                    "age": 0,
                    "updated": True
                }
                self.next_id += 1

        # Delete dead tracks
        dead = [t for t, tr in self.tracks.items() if not tr["updated"] and tr["age"] > self.max_age]
        for t in dead: del self.tracks[t]
        
        # Age others
        for t, tr in self.tracks.items():
            if not tr["updated"]: tr["age"] += 1

        return self.tracks

# =============================================================================
# TRAFFIC MONITOR SYSTEM
# =============================================================================
class TrafficMonitorSystem:
    def __init__(self, source, model_path, line_pos=0.65, conf=0.35):
        self.source = source
        self.line_pos = line_pos
        self.conf = conf
        
        # Load Model
        if not os.path.exists(model_path):
             if os.path.exists("yolov8n.pt"): model_path = "yolov8n.pt"
        print(f"[INFO] Loading Model: {model_path}")
        self.model = YOLO(model_path)
        
        self.tracker = CentroidTracker()
        
        self.stats = {
            "motor": {"patuh": 0, "melanggar": 0},
            "car":   {"patuh": 0, "melanggar": 0}
        }

    def _merge_detections(self, detections: List[Dict]) -> List[Dict]:
        """
        Merges overlapping boxes of the same class to prevent double counting (e.g. Person + Motor).
        Uses a simple NMS-like approach.
        """
        if not detections: return []
        
        # Sort by size (largest first) to keep the main object
        detections.sort(key=lambda x: (x['bbox'][2]-x['bbox'][0])*(x['bbox'][3]-x['bbox'][1]), reverse=True)
        
        merged = []
        used = set()
        
        for i in range(len(detections)):
            if i in used: continue
            
            current = detections[i]
            # Keep as base
            merged.append(current)
            used.add(i)
            
            # Absorb smaller overlaps
            for j in range(i+1, len(detections)):
                if j in used: continue
                
                other = detections[j]
                
                # Check class compatibility (motor absorbs other motors)
                if current['class_key'] == other['class_key']:
                    iou = calculate_iou(current['bbox'], other['bbox'])
                    if iou > 0.3: # If 30% overlap, assume same object
                        used.add(j)
                        # Optionally expand the box to cover both? 
                        # reliable tracking usually just needs one good box.
                        # Let's expand just in case.
                        cx1, cy1, cx2, cy2 = current['bbox']
                        ox1, oy1, ox2, oy2 = other['bbox']
                        current['bbox'] = (min(cx1, ox1), min(cy1, oy1), max(cx2, ox2), max(cy2, oy2))
                        # Update centroid
                        current['centroid'] = ((current['bbox'][0]+current['bbox'][2])//2, 
                                               (current['bbox'][1]+current['bbox'][3])//2)

        return merged

    def draw_dashboard(self, frame, fps):
        h, w = frame.shape[:2]
        pad = 20
        panel_w, panel_h = 420, 300
        
        # Overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (pad, pad), (pad+panel_w, pad+panel_h), COLOR_BG_PANEL, -1)
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
        cv2.rectangle(frame, (pad, pad), (pad+panel_w, pad+panel_h), (80, 80, 80), 1)
        
        # Header
        y = pad + 40
        cv2.putText(frame, "SISTEM MONITORING ETLE", (pad+20, y), FONT, 0.8, COLOR_ACCENT, 2)
        y += 25
        cv2.putText(frame, f"STATUS: RECORDING | FPS: {int(fps)}", (pad+20, y), FONT, 0.5, COLOR_TEXT_SECONDARY, 1)
        y += 10
        cv2.line(frame, (pad+20, y), (pad+panel_w-20, y), (100, 100, 100), 1)
        
        # Table
        y += 30
        headers = ["KENDARAAN", "PATUH", "MELANGGAR"]
        offsets = [20, 200, 300]
        for i, h_txt in enumerate(headers):
            cv2.putText(frame, h_txt, (pad+offsets[i], y), FONT, 0.5, (150,150,150), 1)
            
        y += 35
        # Rows
        for cls_name, display_name in [("motor", "MOTOR"), ("car", "MOBIL")]:
            cv2.putText(frame, display_name, (pad+20, y), FONT, 0.8, COLOR_TEXT_PRIMARY, 2)
            
            p = self.stats[cls_name]["patuh"]
            m = self.stats[cls_name]["melanggar"]
            
            cv2.putText(frame, str(p), (pad+205, y), FONT, 0.8, COLOR_COMPLIANT, 2)
            cv2.putText(frame, str(m), (pad+315, y), FONT, 0.8, COLOR_VIOLATION, 2)
            y += 40
            
        # Summary
        y += 20
        total = self.stats["motor"]["melanggar"] + self.stats["car"]["melanggar"]
        bg_col = COLOR_VIOLATION if total > 0 else (50, 50, 50)
        cv2.rectangle(frame, (pad+20, y-30), (pad+panel_w-20, y+15), bg_col, -1)
        
        msg = f"TOTAL PELANGGARAN: {total}"
        tsz = cv2.getTextSize(msg, FONT, 0.7, 2)[0]
        tx = pad + (panel_w - tsz[0])//2
        cv2.putText(frame, msg, (tx, y-5), FONT, 0.7, COLOR_TEXT_PRIMARY, 2)
        
        return frame

    def run(self):
        src_val = int(self.source) if self.source.isdigit() else self.source
        cap = cv2.VideoCapture(src_val)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        line_x = int(w * self.line_pos)
        
        os.makedirs("results", exist_ok=True)
        writer = cv2.VideoWriter("results/etle_final_output.mp4", 
                                 cv2.VideoWriter_fourcc(*'mp4v'), 30, (w, h))
        
        print(f"[INFO] Started. Line X: {line_x}")
        prev_time = time.time()
        
        while True:
            ret, frame = cap.read()
            if not ret: break
            
            curr_time = time.time()
            fps = 1/(curr_time - prev_time) if (curr_time - prev_time)>0 else 0
            prev_time = curr_time
            
            # Detect
            # 2=car, 3=motor, 5=bus, 7=truck
            results = self.model.predict(frame, conf=self.conf, classes=[2,3,5,7], verbose=False)[0]
            
            raw_dets = []
            if results.boxes:
                for box in results.boxes:
                    coords = box.xyxy[0].cpu().numpy().astype(int)
                    cls_id = int(box.cls[0])
                    name = self.model.names[cls_id]
                    
                    # Logic Mapping
                    l_cls = "motor" if name in ["motorcycle", "bicycle"] else "car"
                    
                    # Store center and box
                    x1,y1,x2,y2 = coords
                    cx, cy = (x1+x2)//2, (y1+y2)//2
                    raw_dets.append({
                        "centroid": (cx, cy),
                        "bbox": (x1,y1,x2,y2),
                        "class_key": l_cls
                    })
                    
            # MERGE DUPLICATES (Fixing the 1 motor = 2 detection bug)
            clean_dets = self._merge_detections(raw_dets)
            
            # TRACK
            tracks = self.tracker.update(clean_dets)
            
            # LOGIC
            for tid, tr in tracks.items():
                if tr["status"] != "detecting": continue
                if len(tr["history"]) < 4: continue
                
                # Check Crossing
                curr = tr["history"][-1][0]
                first = tr["history"][0][0]
                
                # We check if usage spanned across the line
                # Case 1: Started Left, Ended Right (Away)
                # Case 2: Started Right, Ended Left (Towards)
                
                crossed = (first < line_x <= curr) or (first > line_x >= curr)
                
                if crossed:
                    dist = curr - first
                    if abs(dist) > 30: # Stronger movement threshold
                        # Logic:
                        # Neg Delta (Right -> Left) : VIOLATION (Mendekat = Lawan Arah?)
                        # Pos Delta (Left -> Right) : PATUH (Menjauh = OK)
                        
                        if dist < 0:
                            status = "melanggar"
                        else:
                            status = "patuh"
                            
                        # Update Stats
                        tr["status"] = status
                        self.stats[tr["class_key"]][status] += 1
                        
            # DRAW
            cv2.line(frame, (line_x, 0), (line_x, h), (0, 255, 255), 2)
            cv2.putText(frame, "GARIS DETEKSI", (line_x-60, h-30), FONT, 0.6, (0,255,255), 2)
            
            for tid, tr in tracks.items():
                x1,y1,x2,y2 = tr["bbox"]
                st = tr["status"]
                
                color = COLOR_TRACK_MOTOR
                if st == "melanggar": color = COLOR_VIOLATION
                elif st == "patuh": color = COLOR_COMPLIANT
                
                # Box
                cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
                
                # Label
                label = f"ID:{tid} {st.upper()}"
                cv2.putText(frame, label, (x1, y1-10), FONT, 0.5, color, 2)
                
                # Trail
                pts = list(tr["history"])
                for i in range(1, len(pts)):
                    cv2.line(frame, pts[i-1], pts[i], color, 2)
            
            frame = self.draw_dashboard(frame, fps)
            if writer: writer.write(frame)
            cv2.imshow("ETLE Output", frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
        cap.release()
        if writer: writer.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=str, default="sample_videos/Test1.mp4")
    parser.add_argument("--weights", type=str, default=DEFAULT_WEIGHTS)
    args = parser.parse_args()
    
    src = args.source
    if not os.path.exists(src) and not src.isdigit():
        if os.path.exists("sample_videos/Test1.mp4"): src = "sample_videos/Test1.mp4"
        
    app = TrafficMonitorSystem(src, args.weights, line_pos=0.7)
    app.run()
