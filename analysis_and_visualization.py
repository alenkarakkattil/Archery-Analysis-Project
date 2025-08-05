import os
import cv2
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba, bc = a - b, c - b
    dot_product = np.dot(ba, bc)
    magnitude = np.linalg.norm(ba) * np.linalg.norm(bc)
    if magnitude == 0: return 0.0
    cosine_angle = np.clip(dot_product / magnitude, -1.0, 1.0)
    return np.degrees(np.arccos(cosine_angle))

def get_landmark_coords(df, landmark_name):
    row = df[df['Landmark'] == landmark_name]
    if not row.empty:
        return row[['X', 'Y', 'Z']].values[0]
    return np.array([0, 0, 0])

# MAIN ANALYSIS FUNCTION
def analyze_and_visualize(video_name):
    print(f"--- Starting Advanced Analysis for {video_name} ---")

    # Setup Paths 
    frames_dir = os.path.join('frames', video_name)
    keypoints_dir = os.path.join('keypoints', video_name)
    output_dir = 'output_videos'
    os.makedirs(output_dir, exist_ok=True)
    output_video_path = os.path.join(output_dir, f'{video_name}_advanced_analysis.mp4')

    # Load Data
    all_keypoints = []
    csv_files = sorted([f for f in os.listdir(keypoints_dir) if f.endswith('.csv')])
    for csv_file in csv_files:
        frame_id = int(os.path.splitext(csv_file)[0].split('_')[1])
        df = pd.read_csv(os.path.join(keypoints_dir, csv_file))
        df['frame_id'] = frame_id
        all_keypoints.append(df)
    if not all_keypoints: return
    data = pd.concat(all_keypoints).reset_index(drop=True)

    # Calculatating anchor distance and hip position for all frames
    computed_metrics = []
    for frame_id in data['frame_id'].unique():
        frame_data = data[data['frame_id'] == frame_id]
        anchor_dist = np.linalg.norm(get_landmark_coords(frame_data, 'RIGHT_WRIST') - get_landmark_coords(frame_data, 'NOSE'))
        hip_center = (get_landmark_coords(frame_data, 'LEFT_HIP') + get_landmark_coords(frame_data, 'RIGHT_HIP')) / 2
        computed_metrics.append({'frame_id': frame_id, 'anchor_dist': anchor_dist, 'hip_x': hip_center[0], 'hip_y': hip_center[1]})
    
    metrics_df = pd.DataFrame(computed_metrics)
    full_draw_frame_id = metrics_df.loc[metrics_df['anchor_dist'].idxmin()]['frame_id']
    post_draw_df = metrics_df[metrics_df['frame_id'] > full_draw_frame_id]
    if not post_draw_df.empty:
        release_frame_id = post_draw_df.loc[post_draw_df['anchor_dist'].idxmax()]['frame_id']
    else:
        release_frame_id = full_draw_frame_id

    print(f"Full Draw: {full_draw_frame_id}, Release: {release_frame_id}")

    # Setup Video Writer & Plot
    frame_files = sorted([f for f in os.listdir(frames_dir) if f.endswith('.jpg')])
    sample_frame = cv2.imread(os.path.join(frames_dir, frame_files[0]))
    height, width, _ = sample_frame.shape
    out = cv2.VideoWriter(output_video_path, cv2.VideoWriter_fourcc(*'mp4v'), 10, (width * 2, height))
    plt.ioff()
    fig = plt.figure(figsize=(width/100, height/100))
    ax = fig.add_subplot(111, projection='3d')

    #Main Loop for Visualization
    for frame_file in frame_files:
        frame_id = int(os.path.splitext(frame_file)[0].split('_')[1])
        frame = cv2.imread(os.path.join(frames_dir, frame_file))
        frame_data = data[data['frame_id'] == frame_id]
        if frame_data.empty: continue

        # Determine current phase
        if frame_id < full_draw_frame_id: phase = "Drawing"
        elif frame_id <= release_frame_id: phase = "Aiming / Anchor"
        else: phase = "Follow-through"
        
        # Generate Feedback based on Phase
        feedback = [ (f"Phase: {phase}", (255, 255, 0)) ]

        # Stance & Posture Analysis (all phases)
        left_ankle = get_landmark_coords(frame_data, 'LEFT_ANKLE')
        right_ankle = get_landmark_coords(frame_data, 'RIGHT_ANKLE')
        stance_width = np.linalg.norm(left_ankle - right_ankle)
        feedback.append( (f"Stance Width: {stance_width:.2f}m", (255, 255, 255)) )

        # Anchor & Aiming Analysis
        if phase == "Aiming / Anchor":
            anchor_stability = metrics_df.loc[metrics_df['frame_id'] == frame_id]['anchor_dist'].item()
            if anchor_stability > 0.15: # Threshold in meters
                feedback.append( ("Unstable Anchor Point", (0, 0, 255)) )
        
        # Release & Follow-through Analysis
        if phase == "Follow-through":
            bow_hand_pos = get_landmark_coords(frame_data, 'LEFT_WRIST')
            if bow_hand_pos[0] < -0.5:
                feedback.append( ("Bow Hand Jump", (0, 0, 255)) )

        #Drawing  Overlay & 3D Plot
        for i, (text, color) in enumerate(feedback):
            cv2.putText(frame, text, (10, 30 + i * 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        ax.clear()
        landmarks_3d = frame_data[['X', 'Y', 'Z']].values
        ax.scatter(landmarks_3d[:, 0], landmarks_3d[:, 2], -landmarks_3d[:, 1], c='red')
        ax.set_title(f"3D Pose - {phase}")
        ax.set_xlabel('X'); ax.set_ylabel('Z'); ax.set_zlabel('Y')
        ax.set_xlim([-1, 1]); ax.set_ylim([-1, 1]); ax.set_zlim([-1, 1])
        ax.view_init(elev=10., azim=90)
        
        fig.canvas.draw()
        plot_img = np.frombuffer(fig.canvas.tostring_argb(), dtype=np.uint8).reshape(fig.canvas.get_width_height()[::-1] + (4,))
        plot_img_bgr = cv2.cvtColor(plot_img, cv2.COLOR_RGBA2BGR)

        combined_frame = np.hstack((frame, plot_img_bgr))
        out.write(combined_frame)

    out.release()
    plt.close(fig)
    print(f"Advanced analysis for {video_name} complete. Saved to {output_video_path}")

if __name__ == "__main__":
    video_folders = sorted([d for d in os.listdir('frames') if os.path.isdir(os.path.join('frames', d))])
    for video_name in video_folders:
        analyze_and_visualize(video_name)
