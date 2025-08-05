
import cv2
import os

def extract_frames_from_video(video_path, output_folder, every_n=5):
    os.makedirs(output_folder, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    count = 0
    saved = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if count % every_n == 0:
            frame_filename = os.path.join(output_folder, f"frame_{saved:04d}.jpg")
            cv2.imwrite(frame_filename, frame)
            saved += 1
        count += 1

    cap.release()
    print(f"Extracted {saved} frames from {os.path.basename(video_path)}")

def main():
    input_dir = "input_videos"
    output_dir_base = "frames"
    video_files = [f for f in os.listdir(input_dir) if f.endswith(".mp4")]

    for video_file in video_files:
        video_path = os.path.join(input_dir, video_file)
        output_dir = os.path.join(output_dir_base, os.path.splitext(video_file)[0])
        extract_frames_from_video(video_path, output_dir)

if __name__ == "__main__":
    main()
