# 🚦 ETLE Monitoring System (One-Way Enforcement)

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Object_Detection-orange?style=for-the-badge)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer_Vision-green?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Active-success?style=for-the-badge)

A robust Computer Vision system designed for **Smart City** initiatives. This application automatically detects, tracks, and classifies vehicles violating **One-Way (Lawan Arah)** traffic rules in real-time. It features a professional dashboard overlay, rigorous duplicate filtering, and efficient centroid tracking.

---

## 📹 **System Demo**

<div align="center">
  <video src="https://github.com/user-attachments/assets/DEMO_VIDEO_PLACEHOLDER.mp4" width="100%" autoplay loop muted></video>
  <p><i>*Real-time detection of one-way violations. Red boxes indicate violations, green boxes indicate compliant vehicles.*</i></p>
  <!-- NOTE: For GitHub, upload 'detection_demo.mp4' to the release or drag-and-drop into the editor to get a proper asset link -->
  ffmpeg -i detection_demo.mp4 -vf "fps=10,scale=960:-1" detection_demo.gif
  <a href="./detection_demo.mp4">📥 Download Demo Video</a>
</div>

---

## 🧠 **System Architecture**

This project uses a pipeline capability to process video feeds efficiently:

1.  **Input Source**: Accepts CCTV IP streams or prerecorded video files (`.mp4`).
2.  **Object Detection (YOLOv8n)**:
    *   Detects **Motorcycles** and **Cars**.
    *   *Intelligent Filtering*: Ignores pedestrians and non-vehicle objects.
3.  **Preprocessing & NMS**:
    *   **Merge Logic**: Merges overlapping bounding boxes (e.g., Rider overlapping their Bike) to ensure **1 Real Vehicle = 1 Track ID**. prevent double counting.
4.  **Centroid Tracking**:
    *   Assigns unique IDs to objects.
    *   Maintains trajectory history (`deque`) to analyze movement vectors.
5.  **Violation Logic Engine**:
    *   Analyzes the vector movement relative to a virtual geographic boundary (The Line).
    *   **Left ➔ Right**: `PATUH` (Compliant) ✅
    *   **Right ➔ Left**: `MELANGGAR` (Violation) ❌
6.  **Visualization Dashboard**:
    *   Renders a Glassmorphism HUD with real-time counters and status.

---

## 📂 **Project Structure**

```bash
📦 ComputerVision-Etilang-One-Way
 ┣ 📂 assets
 ┃ ┗ 📂 weights
 ┃ ┃ ┗ 📜 yolov8n.pt       # Pre-trained YOLOv8 model
 ┣ 📂 experiments          # Research & deprecated scripts
 ┣ 📂 results Trains       # Output artifacts (videos/logs)
 ┣ 📂 sample_videos        # Test datasets
 ┣ 📂 training             # Training configurations & scripts
 ┣ 📂 utilities            # Helper tools (labeling, etc)
 ┣ 📜 traffic_monitor.py   # 🚀 MAIN APPLICATION CORE
 ┣ 📜 detection_demo.mp4   # Demo output result
 ┗ 📜 README.md            # Documentation
```

---

## 🚀 **Getting Started**

### **Prerequisites**
*   Python 3.8+
*   GPU (Recommended for real-time performance)

### **Installation**
1.  **Clone the repository**
    ```bash
    git clone https://github.com/YourUsername/CV-Etilang-OneWay.git
    cd CV-Etilang-OneWay
    ```

2.  **Install Dependencies**
    ```bash
    pip install ultralytics opencv-python numpy
    ```

### **Usage**
Run the main monitoring script:
```bash
python traffic_monitor.py --source sample_videos/Test1.mp4
```

**Arguments:**
*   `--source`: Path to video file or Camera ID (e.g., `0` for webcam).
*   `--weights`: Path to custom model weights (default: `yolov8n.pt`).
*   `--conf`: Confidence threshold (0.0 - 1.0).

---

## 📈 **Performance & Logic**

| Logic Component | Description |
| :--- | :--- |
| **Object Merging** | Uses Intersection-Over-Union (IoU) to fuse "Rider" and "Motor" boxes into a single entity. |
| **Direction Check** | Calculates `Delta X` over the last 5 frames. Absolute movement > 30px is required to trigger a status change, filtering jitter. |
| **Persistence** | Tracks must exist for >40 frames to be counted, preventing ghost detections. |

---

## 🛡️ **License**
This project is for educational and research purposes.

---
