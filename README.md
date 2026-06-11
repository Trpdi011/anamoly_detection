# Real-Time Anomaly Detection System

## Overview

This project is a real-time AI-powered anomaly detection system developed using YOLOv8 and Computer Vision techniques. The system analyzes video streams and identifies abnormal events, human activities, and security-related situations.

---

## Features

### Phase 1

* Person Detection
* Crowd Count
* Crowd Density Analysis
* Restricted Area Monitoring
* Proximity Monitoring
* Camera Tampering Detection

### Phase 2

* Human Pose Estimation
* Fall Detection
* Fighting / Aggressive Interaction Detection

---

## Technologies Used

* Python
* OpenCV
* YOLOv8
* NumPy
* Scikit-Learn

---

## Project Structure

```text
phase1/
│
├── person_detection/
├── crowd_density/
├── restricted_area/
├── proximity/
└── camera_tampering/

phase2/
│
├── pose_detection/
├── fall_detection/
└── fighting_detection/

requirements.txt
README.md
```

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Run the Project

Navigate to the required module and execute the corresponding Python file.

Example:

```bash
python main_webcam.py
```

---

## Key Achievements

* Real-time person and crowd monitoring.
* Human pose estimation using YOLOv8 Pose.
* Fall detection based on body-angle analysis.
* Aggressive interaction detection using tracking and motion analysis.
* Modular architecture for easy extension and maintenance.

---

## Challenges Faced

* False detections caused by pose estimation inaccuracies.
* Distinguishing falls from normal lying postures.
* Detecting aggressive interactions without a dedicated action-recognition model.
* Real-time performance optimization for webcam streams.

---

## Current Status

All core Phase 1 and Phase 2 modules have been implemented and tested on images, videos, and webcam streams. The project is currently being extended toward integrated anomaly detection and behavior analysis.


