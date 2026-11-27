# 🛡️ RiderShield AI
### Intelligent Motorcycle Helmet Detection & Traffic Video Analytics

<p align="center">
  <strong>Computer Vision • Deep Learning • Multi-Object Tracking</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.13-blue?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/YOLOv8-Object%20Detection-purple" />
  <img src="https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c?logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/OpenCV-Video%20Processing-green?logo=opencv&logoColor=white" />
  <img src="https://img.shields.io/badge/ByteTrack-Multi--Object%20Tracking-orange" />
</p>

---

## Overview

**RiderShield AI** is a computer vision-based traffic monitoring project that identifies motorcycle riders wearing helmets and riders without helmets in traffic footage.

Built using YOLOv8, PyTorch, OpenCV and ByteTrack, the application processes video frames, performs helmet-related object detection, associates detections across consecutive frames and generates annotated videos with structured detection reports.

The project explores how deep learning and video analytics can support automated road-safety monitoring.

### What it does

- Detects riders with helmets and without helmets.
- Tracks detected objects across video frames.
- Displays bounding boxes, class labels and confidence scores.
- Provides frame-wise detection statistics.
- Generates annotated MP4 videos.
- Exports detection records into CSV files.
- Supports tiled inference for processing smaller objects.

---

## System Architecture

The system follows a modular video analytics architecture with four main stages: input acquisition, AI inference, object tracking and output generation.

### Architecture Diagram

```mermaid
flowchart TB
    subgraph INPUT["01  INPUT"]
        A["Traffic Video (.mp4)"]
        B["Webcam"]
    end

    subgraph VISION["02  VIDEO PROCESSING"]
        C["OpenCV Video Capture"]
        D["Frame Extraction"]
    end

    subgraph AI["03  AI DETECTION"]
        E["YOLOv8 Model"]
        F["Detection Filtering"]
        G["Helmet Classification"]
    end

    subgraph TRACK["04  OBJECT TRACKING"]
        H["Supervision"]
        I["ByteTrack"]
        J["Tracking IDs"]
    end

    subgraph OUTPUT["05  OUTPUT & ANALYTICS"]
        K["Frame Annotation"]
        L["Detection Statistics"]
        M["Annotated MP4"]
        N["CSV Report"]
    end

    A --> C
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
    G --> H
    H --> I
    I --> J
    J --> K
    J --> L
    K --> M
    L --> M
    J --> N

    classDef input fill:#1d4ed8,color:#fff,stroke:#60a5fa
    classDef ai fill:#6d28d9,color:#fff,stroke:#a78bfa
    classDef track fill:#047857,color:#fff,stroke:#34d399
    classDef output fill:#92400e,color:#fff,stroke:#fbbf24

    class A,B input
    class E,F,G ai
    class H,I,J track
    class K,L,M,N output
```

### Component Responsibilities

| Component | Responsibility |
|---|---|
| OpenCV | Video reading, frame extraction and video writing |
| YOLOv8 | Detects helmet-related objects |
| PyTorch | Executes deep learning inference |
| Supervision | Detection processing and annotation |
| ByteTrack | Associates detections across frames |
| CSV Logger | Stores detection information |
| Video Writer | Exports processed footage |

---

## Detection Capabilities

The trained YOLOv8 model currently supports two detection classes.

| Class ID | Class | Description |
|---|---|---|
| 0 | With Helmet | Rider detected wearing a helmet |
| 1 | Without Helmet | Rider detected without a helmet |

**Model file:** `models/best.pt`

### Detection Configuration

| Parameter | Configuration |
|---|---|
| Model | YOLOv8 |
| Confidence Threshold | 0.60 |
| Input Image Size | 640 |
| Tracker | ByteTrack |
| Track Activation Threshold | 0.25 |
| Minimum Consecutive Frames | 1 |
| Input | MP4 |
| Output | MP4 |

---

## Technology Stack

The project uses a combination of deep learning, computer vision, object tracking and data processing technologies.

| Technology | Category | Purpose |
|---|---|---|
| Python | Programming Language | Application development |
| PyTorch | Deep Learning | Model inference |
| YOLOv8 | Object Detection | Helmet classification and localization |
| OpenCV | Computer Vision | Video processing |
| ByteTrack | Object Tracking | Detection association |
| Supervision | Vision Utilities | Detection structures and annotations |
| Trackers | Tracking Integration | ByteTrack implementation |
| CSV | Data Handling | Structured report generation |

---

## Hardware Requirements

The application can run inference on a CPU, although processing speed depends on the processor, video resolution and model workload.

### Hardware Configuration

| Component | Requirement |
|---|---|
| Processor | Modern Intel or AMD CPU |
| RAM | 8 GB minimum; 16 GB recommended |
| Storage | SSD recommended |
| GPU | Optional |
| NVIDIA CUDA GPU | Optional for accelerated inference |
| Camera | Optional, for webcam detection |

### Execution Modes

| Mode | Description |
|---|---|
| CPU Inference | Runs the model using the system processor |
| GPU Inference | Can use a compatible NVIDIA GPU and CUDA-enabled PyTorch installation |

**Development note:** The project has been tested in a Windows environment using Python 3.13.7. CPU execution is supported; a dedicated NVIDIA GPU is not required for basic testing.

---

## Software Requirements

| Software / Tool | Purpose |
|---|---|
| Windows 10/11 | Development environment |
| Python 3.13.7 | Runtime |
| Visual Studio Code | Code editor |
| PowerShell | Terminal and command execution |
| Git | Version control |
| GitHub | Source code hosting |
| pip | Package management |
| Virtual Environment | Dependency isolation |

### Python Dependencies

The project uses the following primary packages:

```text
ultralytics
opencv-python
supervision
trackers
```

PyTorch is installed as a dependency where required by the Ultralytics environment.

---

## Repository Structure

```text
RiderShield-AI/
│
├── assets/
│   ├── screenshots/
│   │   ├── detection.png
│   │   ├── tracking.png
│   │   └── statistics.png
│   │
│   └── demo/
│       └── demo.gif
│
├── models/
│   └── best.pt
│
├── videos/
│   └── traffic.mp4
│
├── output/
│
├── detect.py
├── test_model.py
├── video_detect.py
├── video_detect_tiled.py
├── video_detect_v3.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

### Module Description

| File | Function |
|---|---|
| `detect.py` | Webcam-based detection |
| `test_model.py` | Model loading and validation |
| `video_detect.py` | Basic video detection |
| `video_detect_tiled.py` | Tiled video inference |
| `video_detect_v3.py` | Video detection, tracking and CSV reporting |

---

## Visual Demonstration

*Replace the following placeholders with screenshots from your actual application.*

### 01 — Helmet Detection

![Helmet detection screenshot](assets/screenshots/detection.png)

*Helmet and no-helmet detection with bounding boxes and confidence scores.*

### 02 — Multi-Object Tracking

![Object tracking screenshot](assets/screenshots/tracking.png)

*Object tracking with assigned tracking identifiers.*

### 03 — Detection Statistics

![Detection statistics screenshot](assets/screenshots/statistics.png)

*Frame-wise helmet and no-helmet detection statistics.*

### Video Demonstration

![RiderShield AI demonstration](assets/demo/demo.gif)

*Add a short GIF demonstrating the complete video-processing pipeline.*

---

## Installation & Execution

### Prerequisites

- Python 3.13
- Git
- pip
- Traffic footage in MP4 format

### 1. Clone the repository

```bash
git clone https://github.com/shard12/RiderShield-AI.git

cd RiderShield-AI
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Configure the model

Place the trained model at:

```text
models/best.pt
```

### 6. Add traffic footage

Place your test video at:

```text
videos/traffic.mp4
```

### 7. Validate the model

```bash
python test_model.py
```

### 8. Start processing

```bash
python video_detect_v3.py
```

---

## Output & Data Management

The main processing script generates two output artifacts.

### Annotated Video

```text
output/helmet_detection_v3.mp4
```

Contains the processed traffic footage with detection annotations and frame-level statistics.

### Detection Report

```text
output/violation_report.csv
```

| Field | Description |
|---|---|
| Frame | Video frame number |
| Track_ID | Assigned tracking ID |
| Class | Predicted helmet class |
| Confidence | Model confidence score |

**Important:** CSV entries represent detections across frames. Multiple entries can belong to the same rider. They are not automatically unique rider counts or independently verified violations.

---

## Development Roadmap

| Area | Planned Enhancement |
|---|---|
| Detection | Improve small and distant rider detection |
| Tracking | Improve ID consistency during occlusion |
| Analytics | Implement unique rider counting |
| Association | Link riders with their motorcycles |
| Recognition | Explore license plate recognition |
| Monitoring | Integrate live CCTV feeds |
| Dashboard | Develop a web-based analytics interface |

---

## Limitations

- Detection performance depends on image quality, lighting and camera angle.
- Distant and partially obstructed riders may be difficult to detect.
- Tracking IDs can change during occlusion or missed detections.
- Frame-level records should not be interpreted as unique riders.
- Model confidence does not equal model accuracy.
- Automated predictions require validation before enforcement-related use.

---

## Developer

### Sharad AJ

**AI & Machine Learning Enthusiast | Computer Vision Developer**

Interested in building practical intelligent systems using deep learning, machine learning and computer vision.

**GitHub:** [@shard12](https://github.com/shard12)

---

## License

A project license has not yet been selected. Licensing terms will be added before formal open-source distribution.

---

<p align="center">
  <strong>RiderShield AI</strong>
  <br/>
  Intelligent Vision for Safer Roads.
  <br/><br/>
  Developed by <a href="https://github.com/shard12">Sharad AJ</a>
</p>