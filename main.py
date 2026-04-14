import cv2
import torch
from ultralytics import YOLO
import numpy as np


def run_realtime_detection(model_path="yolov8n.pt", conf_threshold=0.5, use_webcam=True, video_path=None):
    """
    Run real-time object detection using YOLO model.
    
    Args:
        model_path (str): Path to YOLO model weights
        conf_threshold (float): Confidence threshold for detections
        use_webcam (bool): Use webcam if True, otherwise use video file
        video_path (str): Path to video file (used if use_webcam is False)
    """
    # Load YOLO model
    model = YOLO(model_path)
    
    # Initialize video capture
    if use_webcam:
        cap = cv2.VideoCapture(0)
    else:
        if video_path is None:
            raise ValueError("video_path must be provided when use_webcam is False")
        cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open {'webcam' if use_webcam else video_path}")
    
    print("Starting real-time detection. Press 'q' to quit.")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to read frame. Exiting...")
            break
        
        # Run YOLO detection
        results = model(frame, conf=conf_threshold, verbose=False)
        
        # Annotate frame with results
        annotated_frame = results[0].plot()
        
        # Display FPS
        fps = 30  # Approximate FPS
        cv2.putText(
            annotated_frame,
            f"FPS: {fps}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )
        
        # Display the frame
        cv2.imshow("YOLO Real-Time Detection", annotated_frame)
        
        # Break loop on 'q' key press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Release resources
    cap.release()
    cv2.destroyAllWindows()
    print("Detection stopped.")


if __name__ == "__main__":
    # Configuration
    MODEL_PATH = "best.pt"  # Pre-trained YOLOv8 nano model
    CONF_THRESHOLD = 0.5
    USE_WEBCAM = None
    VIDEO_PATH = "street.mp4"  # Set this if USE_WEBCAM is False
    
    try:
        run_realtime_detection(
            model_path=MODEL_PATH,
            conf_threshold=CONF_THRESHOLD,
            use_webcam=USE_WEBCAM,
            video_path=VIDEO_PATH
        )
    except Exception as e:
        print(f"Error: {e}")
