import os
import pandas as pd
import numpy as np

#HELPER FUNCTIONS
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

# MAIN REPORT GENERATION FUNCTION
def generate_advanced_report():
    print("--- Generating Advanced Summary Report ---")
    video_folders = sorted([d for d in os.listdir('keypoints') if os.path.isdir(os.path.join('keypoints', d))])
    
    summary_data = []

    for video_name in video_folders:
        keypoints_dir = os.path.join('keypoints', video_name)
        
        # Loading data for the video
        all_keypoints = []
        csv_files = sorted([f for f in os.listdir(keypoints_dir) if f.endswith('.csv')])
        for csv_file in csv_files:
            frame_id = int(os.path.splitext(csv_file)[0].split('_')[1])
            df = pd.read_csv(os.path.join(keypoints_dir, csv_file))
            df['frame_id'] = frame_id
            all_keypoints.append(df)
        if not all_keypoints: continue
        data = pd.concat(all_keypoints).reset_index(drop=True)

        #Perform Analysis for the Report
        # 1. Stance Width
        stance_widths = [np.linalg.norm(get_landmark_coords(data[data['frame_id']==fid], 'LEFT_ANKLE') - get_landmark_coords(data[data['frame_id']==fid], 'RIGHT_ANKLE')) for fid in data['frame_id'].unique()]
        avg_stance_width = np.mean(stance_widths)
        
        # 2. Anchor Point Stability
        metrics_df = pd.DataFrame([
            {'frame_id': fid, 'anchor_dist': np.linalg.norm(get_landmark_coords(data[data['frame_id']==fid], 'RIGHT_WRIST') - get_landmark_coords(data[data['frame_id']==fid], 'NOSE'))}
            for fid in data['frame_id'].unique()
        ])
        full_draw_frame_id = metrics_df.loc[metrics_df['anchor_dist'].idxmin()]['frame_id']
        aiming_frames_df = metrics_df[(metrics_df['frame_id'] >= full_draw_frame_id) & (metrics_df['frame_id'] < full_draw_frame_id + 10)]
        anchor_variance = aiming_frames_df['anchor_dist'].var() if not aiming_frames_df.empty else 0

        # 3. Head Stability
        head_positions = [get_landmark_coords(data[data['frame_id']==fid], 'NOSE') for fid in aiming_frames_df['frame_id']]
        head_variance = np.var(head_positions, axis=0).sum() if head_positions else 0

        #Append to summary
        summary_data.append({
            "Video": video_name,
            "Avg Stance Width (m)": f"{avg_stance_width:.2f}",
            "Anchor Point Variance": f"{anchor_variance:.4f}",
            "Anchor Issue": "Inconsistent" if anchor_variance > 0.001 else "Stable",
            "Head Stability Variance": f"{head_variance:.4f}",
            "Head Issue": "Unstable" if head_variance > 0.0005 else "Stable"
        })

    report_df = pd.DataFrame(summary_data)
    report_df.to_csv('advanced_summary_report.csv', index=False)
    print("Advanced summary report saved to advanced_summary_report.csv")

if __name__ == "__main__":
    generate_advanced_report()
