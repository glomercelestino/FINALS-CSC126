const { ipcRenderer } = require('electron');

class AerialClassificationApp {
    constructor() {
        this.isProcessing = false;
        this.detectionCounts = { civilian: 0, soldier: 0, cevilian: 0 };
        this.apiBaseUrl = 'http://localhost:5000/api';
        this.videoStream = null;
        this.initEventListeners();
        this.initializeCanvas();
        this.checkBackendHealth();
    }

    initEventListeners() {
        document.getElementById('startCamera').addEventListener('click', () => this.startCamera());
        document.getElementById('uploadVideo').addEventListener('click', () => this.uploadVideo());
        document.getElementById('startSimulation').addEventListener('click', () => this.startSimulation());
        document.getElementById('stopAll').addEventListener('click', () => this.stopAll());
        
        document.getElementById('confidenceSlider').addEventListener('input', (e) => {
            const confidence = e.target.value / 100;
            this.updateConfidenceThreshold(confidence);
            const valueDisplay = document.getElementById('confidenceValue');
            if (valueDisplay) {
                valueDisplay.textContent = ` (${Math.round(confidence * 100)}%)`;
            }
        });
    }

    initializeCanvas() {
        const canvas = document.getElementById('outputCanvas');
        canvas.width = 640;
        canvas.height = 480;
    }

    async checkBackendHealth(retries = 20, delay = 500) {
        for (let i = 0; i < retries; i++) {
            try {
                const response = await fetch(`${this.apiBaseUrl}/health`, { 
                    signal: AbortSignal.timeout(3000) 
                });
                const data = await response.json();
                console.log('✅ Backend server is running:', data);
                this.addToLog([{ class_name: 'System', confidence: 1, message: 'Backend connected successfully' }]);
                return true;
            } catch (error) {
                if (i < retries - 1) {
                    if (i === 0) {
                        console.log(`⏳ Starting backend server...`);
                    }
                    await new Promise(resolve => setTimeout(resolve, delay));
                } else {
                    console.error('❌ Backend server is not running:', error);
                    this.addToLog([{ class_name: 'System', confidence: 0, message: 'Backend connection failed - server may still be starting up. Please wait a moment and try again.' }]);
                    return false;
                }
            }
        }
    }

    async startCamera() {
        try {
            this.stopAll(); // Stop any existing streams
            
            const stream = await navigator.mediaDevices.getUserMedia({ 
                video: { width: 640, height: 480 } 
            });
            const videoElement = document.getElementById('inputVideo');
            videoElement.srcObject = stream;
            this.videoStream = stream;
            
            videoElement.onloadedmetadata = () => {
                this.startProcessing();
            };
            
            this.addToLog([{ class_name: 'System', confidence: 1, message: 'Camera started successfully' }]);
        } catch (error) {
            console.error('Error accessing camera:', error);
            this.addToLog([{ class_name: 'System', confidence: 0, message: `Camera error: ${error.message}` }]);
        }
    }

    uploadVideo() {
        const input = document.createElement('input');
        input.type = 'file';
        input.accept = 'video/*,image/*';
        input.onchange = (e) => {
            const file = e.target.files[0];
            if (file) {
                this.stopAll();
                const videoElement = document.getElementById('inputVideo');
                videoElement.style.display = 'block';
                videoElement.src = URL.createObjectURL(file);
                videoElement.loop = true; // Loop the video
                videoElement.onloadeddata = () => {
                    this.addToLog([{ class_name: 'System', confidence: 1, message: `Video loaded: ${file.name} - Starting detection...` }]);
                    // Play the video so frames can be captured
                    videoElement.play().then(() => {
                        this.startProcessing();
                    }).catch(err => {
                        console.error('Error playing video:', err);
                        this.addToLog([{ class_name: 'System', confidence: 0, message: 'Error: Could not play video. Click on video to start.' }]);
                    });
                };
                this.addToLog([{ class_name: 'System', confidence: 1, message: `Loading video: ${file.name}` }]);
            }
        };
        input.click();
    }

    async startSimulation() {
        // Use actual YOLO detection on a test frame
        this.stopAll();
        this.addToLog([{ class_name: 'System', confidence: 1, message: 'Simulation mode started - Loading test image...' }]);
        await this.processSimulationFrame();
    }

    async processSimulationFrame() {
        const video = document.getElementById('inputVideo');
        const canvas = document.getElementById('outputCanvas');
        const ctx = canvas.getContext('2d');
        
        video.style.display = 'none';
        
        // Load a sample aerial image from the training dataset
        const sampleImage = new Image();
        sampleImage.crossOrigin = 'anonymous';
        
        // Use a sample training image from the new dataset location
        const sampleImages = [
            '14ene00061_jpg.rf.79851639f2870843b8296e94975bfbcd.jpg',
            '14ene00071_jpg.rf.499f3390842506f14432f6a30de066b4.jpg',
            '14ene00111_jpg.rf.8a5f0a96bf19cff9445df59cee687d9a.jpg'
        ];
        const randomImage = sampleImages[Math.floor(Math.random() * sampleImages.length)];
        
        sampleImage.onload = async () => {
            // Don't display in input panel - just create canvas for sending to backend
            const inputCanvas = document.createElement('canvas');
            inputCanvas.width = sampleImage.width;
            inputCanvas.height = sampleImage.height;
            const inputCtx = inputCanvas.getContext('2d');
            inputCtx.drawImage(sampleImage, 0, 0);
            
            // Send to backend for detection
            const frameData = inputCanvas.toDataURL('image/jpeg', 0.8);
            
            try {
                const response = await fetch(`${this.apiBaseUrl}/detect`, {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                    },
                    body: JSON.stringify({ frame: frameData })
                });

                if (response.ok) {
                    const result = await response.json();
                    
                    if (result.annotated_frame) {
                        this.displayAnnotatedFrame(result.annotated_frame);
                    } else if (result.detections && result.detections.length > 0) {
                        // Draw boxes if backend didn't return annotated frame
                        ctx.drawImage(sampleImage, 0, 0, canvas.width, canvas.height);
                        this.drawDetectionBoxes(ctx, result.detections);
                    } else {
                        // No detections found
                        ctx.drawImage(sampleImage, 0, 0, canvas.width, canvas.height);
                        ctx.fillStyle = 'rgba(0,0,0,0.7)';
                        ctx.fillRect(0, canvas.height - 40, canvas.width, 40);
                        ctx.fillStyle = '#ffffff';
                        ctx.font = '16px Arial';
                        ctx.fillText('No detections found in this frame', 10, canvas.height - 15);
                    }
                    
                    if (result.detections && result.detections.length > 0) {
                        this.updateDetection(result.detections);
                        this.addToLog([{ class_name: 'System', confidence: 1, message: `Detected ${result.detections.length} person(s) in aerial image` }]);
                    } else {
                        this.addToLog([{ class_name: 'System', confidence: 1, message: 'No detections in sample image. Try uploading aerial footage.' }]);
                    }
                }
            } catch (error) {
                console.error('Error processing simulation frame:', error);
                ctx.fillStyle = '#e74c3c';
                ctx.fillRect(0, 0, canvas.width, canvas.height);
                ctx.fillStyle = '#ffffff';
                ctx.font = '20px Arial';
                ctx.fillText('Backend connection error', 180, 240);
            }
        };
        
        sampleImage.onerror = () => {
            // Fallback if image doesn't load
            ctx.fillStyle = '#34495e';
            ctx.fillRect(0, 0, canvas.width, canvas.height);
            ctx.fillStyle = '#ecf0f1';
            ctx.font = '18px Arial';
            ctx.fillText('Simulation Mode', 240, 220);
            ctx.font = '14px Arial';
            ctx.fillText('Upload aerial footage to detect soldiers and civilians', 120, 250);
            this.addToLog([{ class_name: 'System', confidence: 1, message: 'Upload aerial video/image for detection' }]);
        };
        
        // Load the sample image from the new training dataset location
        sampleImage.src = `../backend/civilian_soldier_working/train/images/${randomImage}`;
    }

    async startProcessing() {
        this.isProcessing = true;
        await this.processVideo();
    }

    async processVideo() {
        const video = document.getElementById('inputVideo');
        const canvas = document.getElementById('outputCanvas');
        const ctx = canvas.getContext('2d');

        // Set canvas size to match video
        if (video.videoWidth > 0) {
            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;
        }

        const processFrame = async () => {
            if (!this.isProcessing) return;

            try {
                // Draw video frame to canvas
                ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

                // Convert canvas to base64 for sending to backend
                const frameData = canvas.toDataURL('image/jpeg', 0.7);
                
                // Send to backend for processing
                const response = await fetch(`${this.apiBaseUrl}/detect`, {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                    },
                    body: JSON.stringify({ frame: frameData })
                });

                if (response.ok) {
                    const result = await response.json();
                    
                    // Log detection results for debugging
                    if (result.detections && result.detections.length > 0) {
                        console.log(`✓ Found ${result.detections.length} detection(s):`, result.detections);
                    }
                    
                    if (result.annotated_frame) {
                        // Display the annotated frame from backend
                        this.displayAnnotatedFrame(result.annotated_frame);
                    } else if (result.detections && result.detections.length > 0) {
                        // If no annotated frame, draw boxes ourselves
                        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
                        this.drawDetectionBoxes(ctx, result.detections);
                    } else {
                        // No detections - show the frame with status overlay
                        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
                        
                        // Add "Scanning..." overlay
                        ctx.fillStyle = 'rgba(0, 0, 0, 0.6)';
                        ctx.fillRect(10, 10, 200, 35);
                        ctx.fillStyle = '#00ff00';
                        ctx.font = 'bold 14px Arial';
                        ctx.fillText('🔍 Scanning... No detections', 20, 32);
                    }
                    
                    if (result.detections && result.detections.length > 0) {
                        this.updateDetection(result.detections);
                    }
                }
            } catch (error) {
                console.error('Error processing frame:', error);
                // If backend fails, just display the original frame
                ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
            }

            // Continue processing
            if (this.isProcessing) {
                setTimeout(() => processFrame(), 100); // ~10 FPS
            }
        };

        processFrame();
    }

    displayAnnotatedFrame(frameBase64) {
        const canvas = document.getElementById('outputCanvas');
        const ctx = canvas.getContext('2d');
        
        const img = new Image();
        img.onload = () => {
            ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
        };
        img.src = `data:image/jpeg;base64,${frameBase64}`;
    }

    drawDetectionBoxes(ctx, detections) {
        detections.forEach(detection => {
            const [x1, y1, x2, y2] = detection.bbox;
            const width = x2 - x1;
            const height = y2 - y1;
            
            // Set color based on class
            let color = '#ffffff';
            if (detection.class_name === 'soldier') {
                color = '#e74c3c'; // Red for soldiers
            } else if (detection.class_name === 'civilian') {
                color = '#27ae60'; // Green for civilians
            }
            
            // Draw bounding box
            ctx.strokeStyle = color;
            ctx.lineWidth = 3;
            ctx.strokeRect(x1, y1, width, height);
            
            // Draw label background
            const label = `${detection.class_name} ${(detection.confidence * 100).toFixed(0)}%`;
            ctx.font = 'bold 16px Arial';
            const textMetrics = ctx.measureText(label);
            const textHeight = 20;
            const padding = 5;
            
            ctx.fillStyle = color;
            ctx.fillRect(x1, y1 - textHeight - padding, textMetrics.width + padding * 2, textHeight + padding);
            
            // Draw label text
            ctx.fillStyle = '#ffffff';
            ctx.fillText(label, x1 + padding, y1 - padding);
        });
    }

    updateDetection(detections) {
        // Reset counts
        this.detectionCounts = { civilian: 0, soldier: 0, cevilian: 0 };
        
        // Count detections
        detections.forEach(det => {
            const className = det.class_name.toLowerCase();
            if (this.detectionCounts.hasOwnProperty(className)) {
                this.detectionCounts[className]++;
            }
        });
        
        this.updateStats();
        this.addToLog(detections);
    }

    updateStats() {
        const total = this.detectionCounts.civilian + this.detectionCounts.soldier + this.detectionCounts.cevilian;
        document.getElementById('totalDetections').textContent = total;
        document.getElementById('civilianCount').textContent = this.detectionCounts.civilian;
        document.getElementById('soldierCount').textContent = this.detectionCounts.soldier;
    }

    addToLog(detections) {
        const logContent = document.getElementById('logContent');
        const timestamp = new Date().toLocaleTimeString();
        
        detections.forEach(detection => {
            const logEntry = document.createElement('div');
            logEntry.style.padding = '2px 0';
            logEntry.style.borderBottom = '1px solid #eee';
            
            if (detection.message) {
                // System message
                logEntry.innerHTML = `<strong>[${timestamp}]</strong> ${detection.message}`;
            } else {
                // Detection message
                const confidencePercent = (detection.confidence * 100).toFixed(1);
                const className = detection.class_name || detection.class;
                logEntry.innerHTML = `<strong>[${timestamp}]</strong> ${className}: ${confidencePercent}%`;
                
                // Color code by class
                if (className === 'soldier') logEntry.style.color = '#e74c3c';
                else if (className === 'civilian') logEntry.style.color = '#27ae60';
                else if (className === 'cevilian') logEntry.style.color = '#f39c12';
            }
            
            logContent.appendChild(logEntry);
        });
        
        // Keep log manageable
        while (logContent.children.length > 50) {
            logContent.removeChild(logContent.firstChild);
        }
        
        logContent.scrollTop = logContent.scrollHeight;
    }

    async updateConfidenceThreshold(threshold) {
        try {
            const response = await fetch(`${this.apiBaseUrl}/update_confidence`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({ threshold: threshold })
            });
            
            if (response.ok) {
                this.addToLog([{ 
                    class_name: 'System', 
                    confidence: 1, 
                    message: `Confidence threshold updated to ${Math.round(threshold * 100)}%` 
                }]);
            }
        } catch (error) {
            console.error('Error updating confidence threshold:', error);
        }
    }

    stopAll() {
        this.isProcessing = false;
        
        // Stop camera stream
        if (this.videoStream) {
            this.videoStream.getTracks().forEach(track => track.stop());
            this.videoStream = null;
        }
        
        // Clear video elements
        const video = document.getElementById('inputVideo');
        video.srcObject = null;
        video.src = '';
        
        // Clear canvas
        const canvas = document.getElementById('outputCanvas');
        const ctx = canvas.getContext('2d');
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        
        this.addToLog([{ class_name: 'System', confidence: 1, message: 'All processes stopped' }]);
    }
}

// Initialize app when DOM is loaded
document.addEventListener('DOMContentLoaded', () => {
    new AerialClassificationApp();
});