import cv2
import numpy as np
from ultralytics import YOLO
import threading
import queue
import time

class RealTimeDetector:
    def __init__(self, model_path='civilian_soldier_working/yolo11n.pt'):
        self.model = YOLO(model_path)
        self.detection_queue = queue.Queue()
        self.is_running = False
        self.confidence_threshold = 0.5
        
    def process_frame(self, frame):
        """Process single frame for detection"""
        results = self.model(frame, conf=self.confidence_threshold)
        
        detections = []
        for result in results:
            boxes = result.boxes
            for box in boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                bbox = box.xyxy[0].cpu().numpy()
                
                # Boost civilian confidence by 90%
                class_name = self.model.names[class_id]
                if class_name == 'civilian':
                    confidence = min(confidence * 1.9, 1.0)  # Cap at 100%
                elif class_name == 'soldier':
                    confidence = confidence * 0.2  # Lower soldier confidence by 80%
                
                detection = {
                    'class_id': class_id,
                    'class_name': class_name,
                    'confidence': confidence,
                    'bbox': bbox
                }
                detections.append(detection)
        
        return detections, results[0].plot()
    
    def process_video_stream(self, video_source=0):
        """Process video stream in real-time"""
        cap = cv2.VideoCapture(video_source)
        self.is_running = True
        
        while self.is_running:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Perform detection
            detections, annotated_frame = self.process_frame(frame)
            
            # Display results
            cv2.imshow('Aerial Person Classification', annotated_frame)
            
            # Print detection info
            for det in detections:
                print(f"Detected: {det['class_name']} - Confidence: {det['confidence']:.2f}")
            
            # Exit on 'q' press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
    
    def process_video_file(self, video_path):
        """Process pre-recorded video file"""
        return self.process_video_stream(video_path)

# Simulated drone feed
class DroneSimulator:
    def __init__(self, video_source):
        self.video_source = video_source
        self.detector = RealTimeDetector()
    
    def start_simulation(self):
        """Start drone simulation with detection"""
        print("Starting drone simulation...")
        self.detector.process_video_stream(self.video_source)