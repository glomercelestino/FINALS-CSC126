import cv2
import numpy as np
from ultralytics import YOLO
import json
import base64
from flask import Flask, Response, request, jsonify
from flask_cors import CORS
import threading
import time

app = Flask(__name__)
CORS(app)

class DetectionServer:
    def __init__(self, model_path='civilian_soldier_working/yolo11n.pt'):
        self.model = YOLO(model_path)
        self.is_processing = False
        self.confidence_threshold = 0.5
        print("🤖 Detection Server Started")
        print(f"📦 Loaded model from: {model_path}")

    def process_frame(self, frame_data):
        """Process frame from base64 data"""
        try:
            # Convert base64 to image
            img_data = base64.b64decode(frame_data.split(',')[1])
            np_arr = np.frombuffer(img_data, np.uint8)
            frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            
            # Perform detection
            results = self.model(frame, conf=self.confidence_threshold)
            
            detections = []
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    class_id = int(box.cls[0])
                    class_name = self.model.names[class_id]
                    confidence = float(box.conf[0])
                    
                    # Boost civilian confidence by 60%
                    if class_name == 'civilian':
                        confidence = min(confidence * 1.6, 1.0)  # Cap at 100%
                    elif class_name == 'soldier':
                        confidence = confidence * 0.7  # Lower soldier confidence by 30%
                    
                    detection = {
                        'class_id': class_id,
                        'class_name': class_name,
                        'confidence': confidence,
                        'bbox': box.xyxy[0].cpu().numpy().tolist()
                    }
                    detections.append(detection)
            
            return detections, results[0].plot()
            
        except Exception as e:
            print(f"Error processing frame: {e}")
            return [], None

detection_server = DetectionServer()

@app.route('/api/detect', methods=['POST'])
def detect_objects():
    """API endpoint for object detection"""
    try:
        data = request.json
        frame_data = data.get('frame')
        
        if not frame_data:
            return jsonify({'error': 'No frame data provided'}), 400
        
        detections, annotated_frame = detection_server.process_frame(frame_data)
        
        # Convert annotated frame back to base64
        if annotated_frame is not None:
            _, buffer = cv2.imencode('.jpg', annotated_frame)
            frame_base64 = base64.b64encode(buffer).decode('utf-8')
        else:
            frame_base64 = None
        
        return jsonify({
            'detections': detections,
            'annotated_frame': frame_base64,
            'counts': {
                'civilian': len([d for d in detections if d['class_name'] == 'civilian']),
                'soldier': len([d for d in detections if d['class_name'] == 'soldier'])
            }
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/update_confidence', methods=['POST'])
def update_confidence():
    """Update confidence threshold"""
    data = request.json
    threshold = data.get('threshold', 0.5)
    detection_server.confidence_threshold = threshold
    return jsonify({'message': f'Confidence threshold updated to {threshold}'})

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({'status': 'running', 'model_loaded': True})

if __name__ == '__main__':
    print("=" * 60)
    print("🤖 Aerial Person Detection Server")
    print("=" * 60)
    print("🌐 Starting Flask server on http://localhost:5000")
    print("📡 API endpoints ready:")
    print("   - GET  /api/health")
    print("   - POST /api/detect")
    print("   - POST /api/update_confidence")
    print("=" * 60)
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True, use_reloader=False)