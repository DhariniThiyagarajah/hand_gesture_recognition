# Hand Gesture Recognition in Python

This project captures webcam input, detects hand landmarks in real-time using MediaPipe, and classifies gestures using OpenCV.

## Features Detected
- **Open Palm** (All fingers extended)
- **Fist** (All fingers folded)
- **Victory** (Index and Middle finger extended)
- **Pointing** (Only Index finger extended)
- **Thumbs Up** (Only Thumb extended)
- **Rock On!** (Thumb, Index, and Pinky extended)
- **Shaka / Call Me** (Thumb and Pinky extended)

## Prerequisites
- Python 3.8 to 3.11 installed on your computer.
- A functional webcam.

## Getting Started in VS Code

### Step 1: Open the Project Folder
1. Open Visual Studio Code.
2. Go to **File** -> **Open Folder...**
3. Navigate to and select:
   `C:\Users\Lenovo\.gemini\antigravity\scratch\hand_gesture_recognition`

### Step 2: Set up a Virtual Environment (Recommended)
Open the integrated terminal in VS Code (Press `Ctrl + `` ` or go to **Terminal** -> **New Terminal**) and run:

```bash
# Create a virtual environment named 'venv'
python -m venv venv

# Activate the virtual environment
# On Windows PowerShell:
.\venv\Scripts\Activate.ps1
# On Windows Command Prompt:
.\venv\Scripts\activate.bat
```

### Step 3: Install Dependencies
With your virtual environment active, run the following command to install `opencv-python` and `mediapipe`:

```bash
pip install -r requirements.txt
```

### Step 4: Run the Script
To run the hand gesture detector:

```bash
python gesture_detector.py
```

- A new window named **"Hand Gesture Recognition"** will pop up showing your webcam feed.
- Hold your hand up in front of the camera.
- The program will draw green lines connecting the joints and print the detected gesture above your hand.
- Press the **ESC** key while focusing on the webcam window to close the program.
