AI Archery Form & Posture Analysis
This project uses computer vision to perform a detailed biomechanical analysis of an archer's form from a video. It automatically detects key phases of the shot, identifies common errors in technique, and provides visual feedback with 2D and 3D visualizations.

Features
Automatic Phase Detection: The model intelligently identifies the "Aiming / Anchor" and "Follow-through" phases of the shot cycle.
Comprehensive Biomechanical Analysis:
    Stance & Posture: Measures stance width and tracks body stability.
    Draw & Shoulder Alignment: Analyzes the angles of the bow arm and drawing arm to ensure proper form.
    Anchor Stability: Quantifies the consistency of the anchor point and head position during the critical aiming phase.
    Release Technique: Detects common post-release errors like a "bow hand jump."
    Multi-Format Visual Feedback:
        Annotated Video Clips: Generates full-length videos with a side-by-side 2D skeleton overlay and a rendered 3D visualization.
        2D Posture Diagrams: Creates detailed summary images of the archer's form at the moment of full draw, highlighting key angles and feedback.
        Adaptive Layout Engine: The generated reports and diagrams automatically adjust their layout to correctly fit both landscape and portrait video orientations.

Project Structure
The project is organized into a modular pipeline, with distinct scripts for each stage of the process.

/
├── input_videos/           # Folder for input videos.
├── frames/                 # Stores extracted image frames for each video.
├── keypoints/              # Stores detected pose landmark data in CSV files.
├── output_videos/          # Contains the final annotated analysis videos.
├── visual_reports/         # Contains detailed PNG diagrams of the archer's form.
│
├── main.py                 # Script to extract frames from videos.
├── pose_detection.py       # Script to run MediaPipe Pose and save keypoints.
├── analysis_and_visualization.py # Script to generate the final analysis videos.
├── generate_visual_report.py # Script to create the 2D summary diagrams.
├── generate_summary.py     # Script to create a final quantitative CSV report.
│
└── requirements.txt        # Lists all project dependencies.
└── README.md               # This file.

Setup and Installation
To run this project, you will need Python 3.8 or newer.

1. Create a Virtual Environment:
It is highly recommended to use a virtual environment to manage dependencies.

# Create the virtual environment
python -m venv venv

# Activate the environment
# On Windows:
.\venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

2. Install Dependencies:
Install all required libraries using the requirements.txt file.
    pip install -r requirements.txt

How to Run the Full Pipeline
The scripts must be run in the following order to process the videos and generate all outputs.

1. Extract Frames:
This reads videos from input_videos/ and saves them as image frames in the frames/ directory.
    python main.py
2. Detect Pose Landmarks:
This analyzes the frames, detects the pose using MediaPipe, and saves the 3D keypoint data to the keypoints/ directory.
    python pose_detection.py
3. Generate Analysis Videos:
This creates the final side-by-side videos with 2D overlays and 3D visualizations, saving them to output_videos/.
    python analysis_and_visualization.py
4. Generate Visual Reports:
This creates the detailed PNG diagrams for the "full draw" moment of each shot, saving them to visual_reports/.
    python generate_visual_report.py
5. Generate Final Summary:
This creates a single summary_report.csv file with a quantitative breakdown of the analysis for all videos.
    python generate_summary.py

Technologies Used
    Python
    OpenCV: For all video and image processing.
    MediaPipe: For 3D pose estimation.
    Pandas: For data manipulation and analysis.
    Matplotlib: For generating the 3D visualizations.