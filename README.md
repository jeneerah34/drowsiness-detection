# 🛡️ MindGuard AI | Driver Drowsiness Detection System

![Python](https://img.shields.io/badge/Python-3.11-blue.svg)
![Flask](https://img.shields.io/badge/Flask-3.0-green.svg)
![MediaPipe](https://img.shields.io/badge/AI-MediaPipe-orange.svg)
![OpenCV](https://img.shields.io/badge/Vision-OpenCV-red.svg)

MindGuard AI is a real-time driver monitoring system that uses computer vision and deep learning to detect signs of drowsiness. By calculating the **Eye Aspect Ratio (EAR)** using facial landmarks, the system can identify when a driver's eyes have been closed for too long and trigger an immediate audio-visual alert.

## ✨ Features
- **Real-time Detection**: Sub-millisecond inference using MediaPipe Face Mesh.
- **Premium UI**: Cyberpunk-themed Glassmorphic dashboard with live telemetry.
- **Dynamic Alerts**: Visual screen pulses and audio alarms when drowsiness is detected.
- **Smart Insights**: AI-driven safety tips and system health monitoring.
- **Low Latency**: Optimized for CPU performance using TFLite.

## 🚀 Getting Started

### Prerequisites
- Python 3.10+
- Webcam

### Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/YOUR_USERNAME/mindguard-ai.git
   cd mindguard-ai
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the application:
   ```bash
   python app.py
   ```
4. Open your browser and navigate to `http://localhost:5000`.

## 🧠 How it Works
The system tracks 468 facial landmarks. It specifically monitors the vertical and horizontal distances of the eyelids to calculate the **EAR**. If the average EAR of both eyes stays below **0.20** for more than **2 seconds**, the alarm is triggered.

## 🛠️ Built With
- **Backend**: Flask, OpenCV, MediaPipe
- **Frontend**: HTML5, CSS3 (Glassmorphism), JavaScript (Vanilla)
- **AI**: MediaPipe Face Mesh (TFLite)

## 📜 License
This project is licensed under the MIT License - see the LICENSE file for details.
