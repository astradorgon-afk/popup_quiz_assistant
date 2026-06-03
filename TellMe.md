# Screen Observer Project

## Overview

The 'Screen Observer' is an application designed to capture and analyze the video feed from a USB HDMI Capture Card, providing real-time visual analysis and contextual processing. This tool is intended to run on a separate machine, ensuring zero dependence or interference with the host machine.

## Core Requirements

### 1. Video Capture
- Use OpenCV to capture the live video feed from a USB HDMI Capture Card.
- The capture device index should be configurable (e.g., `/dev/video0` or a Windows device index).

### 2. AI Analysis
- Every 2-3 seconds, extract a frame from the video feed.
- Send the extracted frame to a Multimodal LLM (like GPT-4o or a local LLaVA model) for visual analysis.
- The AI should perform OCR and object detection to identify the content (e.g., questions, code, text) on the host screen.

### 3. Contextual Processing
- The AI should provide contextual analysis based on the content identified in the video feed.

### 4. User Interface
- Create a minimalist, 'always-on-top' overlay window on the Observer machine.
- Display the AI’s generated answers/analysis based on the video feed in the overlay window.

### 5. System Independence
- Ensure the code has zero dependencies or hooks into the target machine.
- The application should act purely as an external observer.

## Security/Stealth Considerations

### 1. Low Footprint
- The application must be designed to have a low CPU usage to avoid detection.

### 2. Image Preprocessing
- Implement basic image preprocessing (e.g., grayscale, contrast adjustment) before sending frames to the API to reduce bandwidth usage.

## Practical Setup Steps

1. **Split the Signal**: Connect the host machine's HDMI out to the Capture Card. Plug the Capture Card's USB end into the Observer PC.
2. **Clone the Display**: On the Host PC, set the display to "Duplicate" (or use an HDMI splitter if you don't have an extra port).
3. **Run the Observer**: Launch the Python script on the Observer PC.

## Code Structure

The Python code structure includes the following components:

- **Video Capture**: Uses OpenCV to capture the video feed.
- **Frame Preprocessing**: Converts frames to grayscale and enhances contrast using PIL.
- **AI Analysis**: Sends preprocessed frames to a Multimodal LLM API for analysis.
- **User Interface**: Creates an 'always-on-top' overlay window to display the AI’s analysis.

## Code Example

```python
import cv2
import numpy as np
from PIL import Image, ImageEnhance
import requests
import time

# Configuration
CAPTURE_DEVICE = 0 # Change this to the appropriate device index for your capture card
API_ENDPOINT = "https://api.your-llava-model.com/analyze" # Replace with your actual API endpoint
FRAME_INTERVAL = 2 # Time interval in seconds to capture and analyze frames

def capture_frame(cap):
 ret, frame = cap.read()
 if not ret:
 raise Exception("Failed to capture frame")
 return frame

def preprocess_frame(frame):
 # Convert frame to grayscale
 gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
 
 # Enhance contrast
 pil_img = Image.fromarray(gray)
 enhancer = ImageEnhance.Contrast(pil_img)
 enhanced_img = enhancer.enhance(1.5) # Adjust the contrast factor as needed
 
 # Convert back to OpenCV format for further processing
 return np.array(enhanced_img)

def send_to_llm(frame):
 _, img_encoded = cv2.imencode('.jpg', frame)
 response = requests.post(API_ENDPOINT, files={'image': img_encoded.tobytes()})
 if response.status_code == 200:
 return response.json()
 else:
 raise Exception("Failed to send frame to LLM API")

def display_overlay(analysis):
 # Create a window to display the overlay
 overlay_window = cv2.namedWindow('Screen Observer', cv2.WINDOW_NORMAL)
 cv2.setWindowProperty('Screen Observer', cv2.WND_PROP_TOPMOST, 1)
 
 # Display the AI's analysis in the overlay
 cv2.putText(overlay_window, analysis, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
 
 # Show the window
 cv2.imshow('Screen Observer', np.zeros((100, 400, 3), np.uint8)) # Placeholder frame

def main():
 cap = cv2.VideoCapture(CAPTURE_DEVICE)
 if not cap.isOpened():
 raise Exception("Failed to open video capture device")

 try:
 while True:
 frame = capture_frame(cap)
 preprocessed_frame = preprocess_frame(frame)
 analysis = send_to_llm(preprocessed_frame)
 display_overlay(analysis['description']) # Assuming the API returns a 'description' field
 time.sleep(FRAME_INTERVAL)
 finally:
 cap.release()
 cv2.destroyAllWindows()

if __name__ == "__main__":
 main()
