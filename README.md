# Helmet Detection for Motorcycle Riders

## Overview
This is a base model project for detecting motorcycle helmet violations using YOLO (You Only Look Once) object detection. This repository serves as a foundation for testing and improving model accuracy.

## Project Structure
```
helmet-detection/
├── main.py                 # Real-time detection script
├── best.pt                 # Trained YOLO model weights
├── street.mp4              # Sample video for testing
├── model_yolo_helmet_motocycle.ipynb  # Training notebook
├── helmet-yolo/            # YOLO training outputs (gitignored)
└── .gitignore              # Git ignore rules
```

## Features
- Real-time helmet detection using YOLOv8
- Support for webcam and video file input
- Pre-trained model weights included
- Training notebook for model improvement

## Requirements
- Python 3.8+
- OpenCV
- PyTorch
- Ultralytics YOLO
- NumPy

## Usage

### Real-time Detection
```bash
python main.py
```

The script is configured to run detection on `street.mp4` by default. You can modify the following parameters in `main.py`:
- `MODEL_PATH`: Path to YOLO model weights
- `CONF_THRESHOLD`: Confidence threshold (default: 0.5)
- `USE_WEBCAM`: Set to `True` for webcam, `None` for video file
- `VIDEO_PATH`: Path to video file

## Training
The training process is documented in `model_yolo_helmet_motocycle.ipynb`. The trained model outputs and metrics are stored in the `helmet-yolo/helmet_yolo/helmet_detection/` directory.

## Next Steps
- Improve model accuracy through hyperparameter tuning
- Test different YOLO architectures
- Expand dataset for better generalization
- Implement tracking and counting features

## License
This project is for educational and research purposes.
