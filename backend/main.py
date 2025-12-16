import sys
import os
from pathlib import Path

# Add the backend folder to Python path
backend_dir = Path(__file__).parent
sys.path.append(str(backend_dir))

def main():
    """Main entry point for the aerial classification system"""
    print("🚀 Starting Aerial Person Classification System")
    print("=" * 50)
    
    # Check if model is trained
    model_path = 'runs/train/custom_aerial_detection/weights/best.pt'
    
    if not os.path.exists(model_path):
        print("🤖 Model not found. Starting training...")
        from train_model import main as train_main
        train_main()
    else:
        print("✅ Model found. Starting evaluation...")
        from evaluate_model import analyze_performance
        analyze_performance()
    
    print("\n🎯 System ready for real-time detection!")
    print("Run: python backend/real_time_detector.py for real-time detection")

if __name__ == "__main__":
    main()