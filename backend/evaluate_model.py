from ultralytics import YOLO
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import os
from pathlib import Path

class ModelEvaluator:
    def __init__(self, model_path):
        """Initialize with trained model"""
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        self.model = YOLO(model_path)
        print(f" Model loaded from: {model_path}")
    
    def evaluate_on_test_set(self, data_yaml):
        """Evaluate model on test set"""
        if not os.path.exists(data_yaml):
            raise FileNotFoundError(f"Data YAML not found: {data_yaml}")
        
        print(f" Evaluating model on: {data_yaml}")
        results = self.model.val(data=data_yaml)
        return results
    
    def safe_get_metric(self, metrics, metric_name):
        """Safely extract metric values handling different types"""
        if not hasattr(metrics, 'box') or metrics.box is None:
            return None
        
        if hasattr(metrics.box, metric_name):
            value = getattr(metrics.box, metric_name)
            # Handle numpy arrays and scalars
            if hasattr(value, 'tolist'):
                return value.tolist()
            elif hasattr(value, 'item'):
                return value.item()
            return value
        return None
    
    def print_detailed_metrics(self, metrics):
        """Print all available metrics in a readable format"""
        print("\n" + "="*50)
        print(" DETAILED MODEL EVALUATION METRICS")
        print("="*50)
        
        if not hasattr(metrics, 'box') or metrics.box is None:
            print(" No metrics available")
            return
        
        # Main metrics
        map50 = self.safe_get_metric(metrics, 'map50')
        map_val = self.safe_get_metric(metrics, 'map')
        precision = self.safe_get_metric(metrics, 'p')
        recall = self.safe_get_metric(metrics, 'r')
        
        print(f" mAP50:        {map50:.4f}" if isinstance(map50, (int, float)) else f"🎯 mAP50:        {map50}")
        print(f" mAP50-95:     {map_val:.4f}" if isinstance(map_val, (int, float)) else f"🎯 mAP50-95:     {map_val}")
        
        # Precision handling
        if precision is not None:
            if isinstance(precision, list) and len(precision) > 0:
                print(f" Precision:    {np.mean(precision):.4f} (mean)")
                for i, p in enumerate(precision):
                    print(f"   Class {i}:     {p:.4f}")
            elif isinstance(precision, (int, float)):
                print(f" Precision:    {precision:.4f}")
        
        # Recall handling
        if recall is not None:
            if isinstance(recall, list) and len(recall) > 0:
                print(f" Recall:       {np.mean(recall):.4f} (mean)")
                for i, r in enumerate(recall):
                    print(f"   Class {i}:     {r:.4f}")
            elif isinstance(recall, (int, float)):
                print(f" Recall:       {recall:.4f}")
        
        # Additional metrics
        f1_score = self.safe_get_metric(metrics, 'f1')
        if f1_score is not None:
            if isinstance(f1_score, list) and len(f1_score) > 0:
                print(f" F1-Score:     {np.mean(f1_score):.4f} (mean)")
            elif isinstance(f1_score, (int, float)):
                print(f" F1-Score:     {f1_score:.4f}")
        
        # Performance interpretation
        print("\n📈 PERFORMANCE INTERPRETATION:")
        if isinstance(map50, (int, float)):
            if map50 >= 0.9:
                print("    EXCELLENT - Ready for production!")
            elif map50 >= 0.7:
                print("    GOOD - Solid performance")
            elif map50 >= 0.5:
                print("    FAIR - Consider more training/data")
            else:
                print("    POOR - Needs improvement")
    
    def generate_confusion_matrix(self, data_yaml, save_path='confusion_matrix.png'):
        """Generate confusion matrix from validation results"""
        print("\n Generating confusion matrix...")
        
        # Run validation to get predictions
        results = self.model.val(data=data_yaml, save=True)
        
        # Check if we have the necessary data for confusion matrix
        if hasattr(results, 'confusion_matrix') and results.confusion_matrix is not None:
            cm = results.confusion_matrix.matrix
            
            plt.figure(figsize=(10, 8))
            sns.heatmap(cm, 
                       annot=True, 
                       fmt='d', 
                       cmap='Blues',
                       xticklabels=['Civilian', 'Soldier', 'Cevilian'],  # Updated for your 3 classes
                       yticklabels=['Civilian', 'Soldier', 'Cevilian'])
            plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
            plt.ylabel('True Label', fontsize=12)
            plt.xlabel('Predicted Label', fontsize=12)
            plt.tight_layout()
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"Confusion matrix saved to: {save_path}")
        else:
            print(" Confusion matrix data not available in results")
            print(" Try running validation with save=True parameter")
    
    def process_detections(self, results):
        """Process detection results - FIXED VERSION"""
        detections = []
        
        for result in results:
            if result.boxes is not None and len(result.boxes) > 0:
                boxes = result.boxes
                for box in boxes:
                    detection = {
                        'class_id': int(box.cls[0]),
                        'class_name': self.model.names[int(box.cls[0])],
                        'confidence': float(box.conf[0]),
                        'bbox': box.xyxy[0].cpu().numpy().tolist()
                    }
                    detections.append(detection)
        
        return detections
    
    def test_various_conditions(self, test_videos):
        """Test model under various conditions - FIXED VERSION"""
        performance_metrics = {}
        
        if not test_videos:
            print(" No test videos provided")
            return performance_metrics
        
        for video_path in test_videos:
            if not os.path.exists(video_path):
                print(f"Video not found: {video_path}")
                continue
            
            print(f"🎥 Processing video: {video_path}")
            cap = cv2.VideoCapture(video_path)
            detections = []
            total_frames = 0
            successful_frames = 0
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                try:
                    results = self.model(frame, verbose=False)
                    frame_detections = self.process_detections(results)
                    detections.extend(frame_detections)
                    successful_frames += 1
                except Exception as e:
                    print(f"Error processing frame: {e}")
                
                total_frames += 1
            
            cap.release()
            
            performance_metrics[video_path] = {
                'total_detections': len(detections),
                'frames_processed': total_frames,
                'successful_frames': successful_frames,
                'detection_rate': len(detections) / successful_frames if successful_frames > 0 else 0,
                'frame_success_rate': successful_frames / total_frames if total_frames > 0 else 0
            }
            
            print(f"  Processed {total_frames} frames, {len(detections)} detections")
        
        return performance_metrics
    
    def test_on_images(self, image_folder):
        """Test model on individual images"""
        if not os.path.exists(image_folder):
            print(f" Image folder not found: {image_folder}")
            return {}
        
        image_files = list(Path(image_folder).glob("*.*"))
        image_files = [f for f in image_files if f.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']]
        
        if not image_files:
            print(f"No images found in: {image_folder}")
            return {}
        
        print(f" Testing on {len(image_files)} images from: {image_folder}")
        
        results = {}
        for img_path in image_files:
            try:
                image = cv2.imread(str(img_path))
                if image is None:
                    continue
                
                detection_results = self.model(image, verbose=False)
                detections = self.process_detections(detection_results)
                
                results[str(img_path)] = {
                    'detections': detections,
                    'detection_count': len(detections),
                    'classes_detected': list(set([d['class_name'] for d in detections]))
                }
                
                print(f"   📸 {img_path.name}: {len(detections)} detections")
                
            except Exception as e:
                print(f"⚠️  Error processing {img_path}: {e}")
        
        return results

def analyze_performance():
    """Main performance analysis function - FIXED VERSION"""
    print("🔍 Starting Model Performance Analysis")
    print("="*50)
    
    # Use the correct model path from your training
    model_path = 'runs/train/custom_aerial_detection/weights/best.pt'
    data_yaml = 'custom_data.yaml'
    
    # Check if files exist
    if not os.path.exists(model_path):
        print(f" Model not found at: {model_path}")
        print(" Looking for alternative model paths...")
        # Try to find the model
        possible_paths = [
            'best.pt',
            'runs/train/custom_aerial_detection/weights/best.pt',
            'runs/train/aerial_person_detection/weights/best.pt'
        ]
        for path in possible_paths:
            if os.path.exists(path):
                model_path = path
                print(f"Found model at: {model_path}")
                break
        else:
            print(" No model found. Please train the model first.")
            return
    
    if not os.path.exists(data_yaml):
        print(f"Data YAML not found: {data_yaml}")
        return
    
    try:
        # Initialize evaluator
        evaluator = ModelEvaluator(model_path)
        
        # Evaluate on test set
        metrics = evaluator.evaluate_on_test_set(data_yaml)
        
        # Print detailed metrics
        evaluator.print_detailed_metrics(metrics)
        
        # Generate confusion matrix
        evaluator.generate_confusion_matrix(data_yaml)
        
        # Test on sample images if available
        test_image_folder = 'datasets/custom/images/val'
        if os.path.exists(test_image_folder):
            image_results = evaluator.test_on_images(test_image_folder)
            print(f"\n Image Testing Results:")
            print(f"   Processed {len(image_results)} images")
        
        print("\n Performance analysis completed!")
        
    except Exception as e:
        print(f"Error during performance analysis: {e}")

# Additional utility function for quick testing
def quick_test(model_path, image_path):
    """Quick test on a single image"""
    if not os.path.exists(model_path):
        print(f"Model not found: {model_path}")
        return
    
    if not os.path.exists(image_path):
        print(f"Image not found: {image_path}")
        return
    
    evaluator = ModelEvaluator(model_path)
    results = evaluator.test_on_images(os.path.dirname(image_path))
    
    if results:
        img_key = list(results.keys())[0]
        detections = results[img_key]['detections']
        print(f"\n🔍 Detection results for {os.path.basename(image_path)}:")
        for det in detections:
            print(f"   {det['class_name']}: {det['confidence']:.3f}")

if __name__ == "__main__":
    analyze_performance()
    
    # Example of quick testing
    # quick_test('runs/train/custom_aerial_detection/weights/best.pt', 'test_image.jpg')