# 🚦 ETLE Monitoring System (One-Way Enforcement)

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Object_Detection-orange?style=for-the-badge)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer_Vision-green?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Active-success?style=for-the-badge)

A **Computer Vision–based traffic enforcement system** designed to support **Smart City** initiatives.  
This system automatically detects, tracks, and classifies vehicles violating **one-way (lawan arah)** traffic rules in real time using deep learning and motion analysis.

The application features **robust object filtering**, **centroid-based tracking**, and a **professional dashboard overlay** to ensure accurate and reliable violation detection.

---

## 📹 System Demo

<p align="center">
  <img src="detection_demo.gif" width="100%" />
</p>

<p align="center">
  <i>
    Real-time detection of one-way traffic violations.<br/>
    Red bounding boxes indicate violations, green boxes indicate compliant vehicles.
  </i>
</p>

---

### 🎞 Convert Video to GIF (Optional)

To display an auto-playing demo on GitHub README, convert the output video to GIF using `ffmpeg`:

```bash
ffmpeg -i input.mp4 -vf "fps=8,scale=800:-1" demo.gif


## 🧠 System Architecture

The system processes video streams through a structured pipeline:

1. **Input Source**  
   Supports CCTV IP streams and prerecorded video files (`.mp4`).

2. **Object Detection (YOLOv8n)**  
   - Detects **motorcycles** and **cars**  
   - Filters out non-vehicle objects (e.g., pedestrians)

3. **Preprocessing & NMS**  
   - Merges overlapping detections (e.g., rider + motorcycle)  
   - Ensures **1 real vehicle = 1 tracking ID**, preventing double counting

4. **Centroid Tracking**  
   - Assigns persistent IDs to vehicles  
   - Maintains trajectory history using a deque structure

5. **Violation Logic Engine**  
   - Analyzes movement direction relative to a virtual boundary  
   - **Left → Right** → `PATUH` (Compliant) ✅  
   - **Right → Left** → `MELANGGAR` (Violation) ❌  

6. **Visualization Dashboard**  
   - Displays a glassmorphism-style HUD  
   - Shows real-time counters, IDs, and violation status

---

## 📂 Project Structure

```bash
📦 ComputerVision-Etilang-One-Way
 ┣ 📂 assets
 ┃ ┗ 📂 weights
 ┃   ┗ 📜 yolov8n.pt        # Pre-trained YOLOv8 model
 ┣ 📂 experiments           # Research & deprecated scripts
 ┣ 📂 results               # Output videos & logs
 ┣ 📂 sample_videos         # Test datasets
 ┣ 📂 training              # Training configs & scripts
 ┣ 📂 utilities             # Helper tools (labeling, etc.)
 ┣ 📜 traffic_monitor.py    # 🚀 Main application
 ┣ 📜 detection_demo.gif    # Demo visualization
 ┗ 📜 README.md             # Documentation
