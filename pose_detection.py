import cv2
import os
import mediapipe as mp
import csv

def extract_pose_from_frames(frames_folder, output_folder):
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(
        static_image_mode=True, 
        model_complexity=2, 
        min_detection_confidence=0.75
    )
    mp_drawing = mp.solutions.drawing_utils

    os.makedirs(output_folder, exist_ok=True)

    frame_files = sorted([f for f in os.listdir(frames_folder) if f.endswith(".jpg")])

    for frame_file in frame_files:
        frame_path = os.path.join(frames_folder, frame_file)
        image = cv2.imread(frame_path)
        if image is None:
            continue

        results = pose.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

        if results.pose_landmarks:
            csv_filename = os.path.join(output_folder, frame_file.replace(".jpg", ".csv"))
            with open(csv_filename, mode='w', newline='') as file:
                writer = csv.writer(file)
                writer.writerow(["Index", "Landmark", "X", "Y", "Z", "Visibility"])
                for idx, landmark in enumerate(results.pose_landmarks.landmark):
                    writer.writerow([idx, mp_pose.PoseLandmark(idx).name,
                                     landmark.x, landmark.y, landmark.z, landmark.visibility])

def main():
    base_frames_dir = "frames"
    base_output_dir = "keypoints"
    video_dirs = [d for d in os.listdir(base_frames_dir) if os.path.isdir(os.path.join(base_frames_dir, d))]

    for video_dir in video_dirs:
        input_path = os.path.join(base_frames_dir, video_dir)
        output_path = os.path.join(base_output_dir, video_dir)
        extract_pose_from_frames(input_path, output_path)
        print(f"Processed pose data for {video_dir}")

if __name__ == "__main__":
    main()
