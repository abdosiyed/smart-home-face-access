# smart-home-face-access

Real-time face recognition system using OpenCV and YuNet, with MQTT integration for smart home automation (ESP32). Automatically controls door locks and entrance lighting for recognized residents.

## Features

- **Real-time face detection** using YuNet (ONNX) for fast and accurate detection
- **Face recognition** using OpenCV's LBPH recognizer
- **Live training** — capture face samples directly from the RTSP camera stream
- **Unknown face logging** — automatically saves snapshots of unrecognized faces
- **RTSP stream support** — works with IP cameras over RTSP
- **Smart home integration** *(coming soon)* — MQTT communication with ESP32 to:
  - Unlock the door for recognized residents
  - Turn on entrance lights automatically

## Requirements

- Python 3.8+
- OpenCV with contrib modules (`opencv-contrib-python`)
- NumPy
- An IP camera with RTSP support

### Models

Download and place the following model in the `models/` directory:

- [`face_detection_yunet_2023mar.onnx`](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) — YuNet face detection model

## Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/smart-home-face-access.git
cd smart-home-face-access

# Create virtual environment
python -m venv venv
venv\Scripts\activate   # Windows
# source venv/bin/activate  # Linux/macOS

# Install dependencies
pip install opencv-contrib-python numpy
```

## Usage

1. Update the `RTSP_URL` in `cameratest.py` with your camera's RTSP address.
2. Place the YuNet model file in the `models/` directory.
3. Run the program:

```bash
python cameratest.py
```

### Controls

| Key | Action |
|-----|--------|
| `t` | Train a new face from the live camera stream |
| `q` / `Esc` | Quit |

## Project Structure

```
smart-home-face-access/
├── cameratest.py          # Main application
├── known_faces/           # Stored face training images
├── unknown_faces/         # Auto-saved unknown face snapshots
├── models/                # DNN model files
│   └── face_detection_yunet_2023mar.onnx
└── README.md
```

## Roadmap

- [x] Face detection with YuNet
- [x] Face recognition with LBPH
- [x] Live training from camera stream
- [x] Unknown face logging
- [ ] MQTT integration for ESP32 communication
- [ ] Door lock control for known faces
- [ ] Entrance light automation
- [ ] Web dashboard for monitoring

## License

MIT
