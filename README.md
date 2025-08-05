
# AI Archery Form & Posture Analysis

This project uses computer vision to perform a detailed biomechanical analysis of an archer's form from a video. It automatically detects key phases of the shot, identifies common errors in technique, and provides rich visual feedback with 2D and 3D visualizations.

## Features

### Automatic Phase Detection
- The model intelligently identifies the "Aiming / Anchor" and "Follow-through" phases of the shot cycle.

### Comprehensive Biomechanical Analysis
- Stance & Posture: Measures the archer's stance width and tracks body stability.
- Draw & Shoulder Alignment: Analyzes the angles of the bow arm and drawing arm to ensure proper form.
- Anchor Stability: Quantifies the consistency of the anchor point and head position during the critical aiming phase.
- Release Technique: Detects common post-release errors like a "bow hand jump."

### Multi-Format Visual Feedback
- Annotated Video Clips: Full-length videos with a side-by-side 2D skeleton overlay and a rendered 3D visualization.
- 2D Posture Diagrams: Summary images of the archer's form at full draw, highlighting key angles and feedback.
- Adaptive Layout Engine: Automatically adjusts to landscape and portrait videos.

## Project Structure

```
/
├── input_videos/             # Folder for input videos.
├── frames/                   # Stores extracted image frames.
├── keypoints/                # MediaPipe 3D pose data in CSV format.
├── output_videos/            # Final annotated analysis videos.
├── visual_reports/           # PNG diagrams of archer's form.
│
├── main.py                   # Extract frames from video.
├── pose_detection.py         # Detect pose keypoints.
├── analysis_and_visualization.py  # Generate annotated videos.
├── generate_visual_report.py # Create 2D summary diagrams.
├── generate_summary.py       # Quantitative summary CSV.
│
├── requirements.txt          # Dependencies list.
└── README.md                 # Project documentation.
```

## Setup and Installation

### 1. Create a Virtual Environment
```bash
python -m venv venv
```

### 2. Activate the Environment
- On Windows:
```bash
.env\Scriptsctivate
```

- On macOS/Linux:
```bash
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

## How to Run the Full Pipeline

Run the scripts in the following order:

### 1. Extract Frames
```bash
python main.py
```

### 2. Detect Pose Landmarks
```bash
python pose_detection.py
```

### 3. Generate Analysis Videos
```bash
python analysis_and_visualization.py
```

### 4. Generate Visual Reports
```bash
python generate_visual_report.py
```

### 5. Generate Final Summary
```bash
python generate_summary.py
```

## Technologies Used

- Python
- OpenCV – Video and image processing
- MediaPipe – 3D pose estimation
- Pandas – Data manipulation and analysis
- Matplotlib – 2D and 3D visualizations

## Contact

For feedback or questions, reach out to the developer.
