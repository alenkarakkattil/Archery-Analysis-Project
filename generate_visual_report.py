import os
import cv2
import pandas as pd
import numpy as np
import mediapipe as mp

# HELPER FUNCTIONS
def calculate_angle(a, b, c):
    """Calculates angle at point b from points a, b, and c."""
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba, bc = a - b, c - b
    dot_product = np.dot(ba, bc)
    magnitude = np.linalg.norm(ba) * np.linalg.norm(bc)
    if magnitude == 0: return 0.0
    cosine_angle = np.clip(dot_product / magnitude, -1.0, 1.0)
    return np.degrees(np.arccos(cosine_angle))

def get_landmark_coords(df, landmark_name):
    """Extracts X, Y coordinates for a given landmark from a DataFrame."""
    row = df[df['Landmark'] == landmark_name]
    if not row.empty:
        return row[['X', 'Y']].values[0]
    return np.array([0, 0])

# MAIN REPORT GENERATION FUNCTION
def create_visual_reports():
    """
    Generates a 2D posture diagram for the 'full draw' frame of each video,
    annotated with feedback and key angles.
    """
    print("--- Generating 2D Visual Reports ---")
    video_folders = sorted([d for d in os.listdir('keypoints') if os.path.isdir(os.path.join('keypoints', d))])
    output_dir = 'visual_reports'
    os.makedirs(output_dir, exist_ok=True)
    
    mp_pose = mp.solutions.pose

    for video_name in video_folders:
        keypoints_dir = os.path.join('keypoints', video_name)
        frames_dir = os.path.join('frames', video_name)
        
        all_keypoints = []
        csv_files = sorted([f for f in os.listdir(keypoints_dir) if f.endswith('.csv')])
        for csv_file in csv_files:
            frame_id = int(os.path.splitext(csv_file)[0].split('_')[1])
            df = pd.read_csv(os.path.join(keypoints_dir, csv_file))
            df['frame_id'] = frame_id
            all_keypoints.append(df)
        if not all_keypoints: continue
        data = pd.concat(all_keypoints).reset_index(drop=True)

        metrics_df = pd.DataFrame([
            {'frame_id': fid, 'anchor_dist': np.linalg.norm(get_landmark_coords(data[data['frame_id']==fid], 'RIGHT_WRIST') - get_landmark_coords(data[data['frame_id']==fid], 'NOSE'))}
            for fid in data['frame_id'].unique()
        ])
        if metrics_df.empty: continue
        full_draw_frame_id = metrics_df.loc[metrics_df['anchor_dist'].idxmin()]['frame_id']
        
        frame_file = f"frame_{int(full_draw_frame_id):04d}.jpg"
        frame_path = os.path.join(frames_dir, frame_file)
        if not os.path.exists(frame_path): continue
        
        frame = cv2.imread(frame_path)
        height, width, _ = frame.shape
        frame_data = data[data['frame_id'] == full_draw_frame_id]

        # Manual Skeleton Drawing
        landmarks = {row['Landmark']: (row['X'] * width, row['Y'] * height) for _, row in frame_data.iterrows()}
        for connection in mp_pose.POSE_CONNECTIONS:
            start_landmark_name = mp_pose.PoseLandmark(connection[0]).name
            end_landmark_name = mp_pose.PoseLandmark(connection[1]).name
            if start_landmark_name in landmarks and end_landmark_name in landmarks:
                start_point = tuple(np.array(landmarks[start_landmark_name]).astype(int))
                end_point = tuple(np.array(landmarks[end_landmark_name]).astype(int))
                cv2.line(frame, start_point, end_point, (245, 66, 230), 2)
        for landmark_name, point in landmarks.items():
            cv2.circle(frame, tuple(np.array(point).astype(int)), 4, (245, 117, 66), -1)

        # Annotate with Angles and Feedback
        left_shoulder = get_landmark_coords(frame_data, 'LEFT_SHOULDER') * [width, height]
        left_elbow = get_landmark_coords(frame_data, 'LEFT_ELBOW') * [width, height]
        left_wrist = get_landmark_coords(frame_data, 'LEFT_WRIST') * [width, height]
        
        right_shoulder = get_landmark_coords(frame_data, 'RIGHT_SHOULDER') * [width, height]
        right_elbow = get_landmark_coords(frame_data, 'RIGHT_ELBOW') * [width, height]
        right_wrist = get_landmark_coords(frame_data, 'RIGHT_WRIST') * [width, height]

        bow_arm_angle = calculate_angle(left_shoulder, left_elbow, left_wrist)
        draw_arm_angle = calculate_angle(right_shoulder, right_elbow, right_wrist)

        is_portrait = height > width

        if is_portrait:
            bow_angle_pos = (left_elbow + [10, -10]).astype(int)
            draw_angle_pos = (right_elbow + [10, -10]).astype(int)
            font_scale = 0.5
            box_height = 65
            y_start = 5
        else:
            bow_angle_pos = (left_elbow + [-40, -20]).astype(int)
            draw_angle_pos = (right_elbow + [10, -20]).astype(int)
            font_scale = 0.7
            box_height = 80
            y_start = height - 85
            
        cv2.line(frame, tuple(left_shoulder.astype(int)), tuple(left_elbow.astype(int)), (0, 255, 0), 3)
        cv2.line(frame, tuple(left_elbow.astype(int)), tuple(left_wrist.astype(int)), (0, 255, 0), 3)
        cv2.putText(frame, f"{bow_arm_angle:.1f}", tuple(bow_angle_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        color = (0, 0, 255) if draw_arm_angle > 100 else (0, 255, 0)
        cv2.line(frame, tuple(right_shoulder.astype(int)), tuple(right_elbow.astype(int)), color, 3)
        cv2.line(frame, tuple(right_elbow.astype(int)), tuple(right_wrist.astype(int)), color, 3)
        cv2.putText(frame, f"{draw_arm_angle:.1f}", tuple(draw_angle_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        
        box_width = width - 10
        cv2.rectangle(frame, (5, y_start), (box_width, y_start + box_height), (0, 0, 0), -1)
        cv2.putText(frame, f"Analysis for: {video_name}", (10, y_start + 25), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2)
        feedback_text = "ERROR: Raise drawing elbow" if draw_arm_angle > 100 else "OK: Good elbow alignment"
        cv2.putText(frame, feedback_text, (10, y_start + 55), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 2)

        output_path = os.path.join(output_dir, f"{video_name}_diagram.png")
        cv2.imwrite(output_path, frame)
        print(f"Saved diagram for {video_name} to {output_path}")

if __name__ == "__main__":
    create_visual_reports()
