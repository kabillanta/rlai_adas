import cv2
import os
import random
import pandas as pd
import albumentations as A
from tqdm import tqdm

# --- 1. YOUR EXACT FOLDER SETUP ---
# Reading from your newly unzipped BDD100K folder
INPUT_VIDEO_DIR = r".\bdd100k_videos_train_00\bdd100k\videos\train" 
BASE_OUTPUT_DIR = r".\ADAS_Research\Dataset_Corrupted"

# The 4 specific weather conditions from your methodology
CONDITIONS = ['glare', 'blur', 'rain', 'fog']

# Create the output folders automatically
for cond in CONDITIONS:
    os.makedirs(os.path.join(BASE_OUTPUT_DIR, cond), exist_ok=True)

# --- 2. THE MATHEMATICAL INTENSITY CURVE ---
def get_exponential_intensity(frame_idx, t_start, t_peak):
    """Calculates how intense the weather should be at this exact frame."""
    if frame_idx < t_start: 
        return 0.0
    elif t_start <= frame_idx <= t_peak:
        # Exponential ramp-up to simulate sudden environmental shifts
        return ((frame_idx - t_start) / (t_peak - t_start)) ** 2
    else: 
        return 1.0

# --- 3. THE WEATHER INJECTION (OPENCV + ALBUMENTATIONS) ---
def apply_transition(image_rgb, intensity, condition):
    """Applies the specific visual distortion based on the math."""
    if intensity == 0:
        return image_rgb # No weather yet, return normal image

    if condition == 'glare':
        # Simulates a sudden tunnel exit into bright sunlight
        aug = A.Compose([
            A.RandomBrightnessContrast(brightness_limit=(0.5 * intensity, 1.5 * intensity), 
                                       contrast_limit=(-0.2 * intensity, 0.2 * intensity), p=1.0)
        ])
    elif condition == 'blur':
        # Simulates sudden hard braking or hitting a pothole
        k_size = max(3, int(25 * intensity))
        if k_size % 2 == 0: k_size += 1 # Kernel size must be an odd number
        aug = A.Compose([A.MotionBlur(blur_limit=(k_size, k_size), p=1.0)])
        
    elif condition == 'rain':
        # Simulates a sudden splash or heavy downpour
        aug = A.Compose([
            A.RandomRain(slant_lower=-10, slant_upper=10, drop_length=20, drop_width=2, 
                         blur_value=int(3 * intensity)+1, brightness_coefficient=0.9, p=1.0)
        ])
        
    elif condition == 'fog':
        # Simulates sudden atmospheric scattering
        fog_alpha = min(1.0, 0.3 + (0.6 * intensity)) 
        aug = A.Compose([
            A.RandomFog(fog_coef_lower=fog_alpha, fog_coef_upper=fog_alpha, alpha_coef=0.08, p=1.0)
        ])

    return aug(image=image_rgb)['image']

# --- 4. THE MAIN EXECUTION LOOP ---
def generate_dataset(num_videos_to_test=100):
    # Grab the actual video files
    all_videos = [f for f in os.listdir(INPUT_VIDEO_DIR) if f.endswith(('.mov', '.mp4'))]
    if not all_videos:
        print(f"❌ Could not find videos in {INPUT_VIDEO_DIR}. Check your path!")
        return
        
    selected_videos = random.sample(all_videos, min(num_videos_to_test, len(all_videos)))
    
    T_START, T_PEAK = 50, 65 # Weather starts at frame 50, maxes out at 65
    MAX_FRAMES = 150         # Total length of our test sequence
    master_log = []

    print(f"🚀 Generating Research Data: {len(selected_videos)} videos across 4 conditions...")
    
    for video_name in selected_videos:
        video_path = os.path.join(INPUT_VIDEO_DIR, video_name)
        vid_id = video_name.split('.')[0]
        
        for condition in CONDITIONS:
            cap = cv2.VideoCapture(video_path)
            frame_count = 0
            
            # tqdm creates a clean progress bar in your terminal
            for _ in tqdm(range(MAX_FRAMES), desc=f"{vid_id} -> {condition.upper()}"):
                ret, frame = cap.read()
                if not ret: break
                
                # Get the math for this specific frame
                intensity = get_exponential_intensity(frame_count, T_START, T_PEAK)
                
                # OpenCV uses BGR, but Albumentations needs RGB. Convert back and forth.
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_aug = apply_transition(frame_rgb, intensity, condition)
                final_frame = cv2.cvtColor(frame_aug, cv2.COLOR_RGB2BGR)

                # Save the corrupted frame
                file_name = f"{vid_id}_{condition}_f{frame_count:04d}.png"
                save_path = os.path.join(BASE_OUTPUT_DIR, condition, file_name)
                cv2.imwrite(save_path, final_frame)
                
                # Log the data for the AI benchmark in Phase 2
                master_log.append({
                    "video_id": vid_id,
                    "condition": condition,
                    "frame_id": frame_count,
                    "intensity": round(intensity, 4),
                    "file_path": save_path
                })
                
                frame_count += 1
            cap.release()

    # Save the master tracking spreadsheet
    csv_path = os.path.join(BASE_OUTPUT_DIR, "master_transition_metadata.csv")
    pd.DataFrame(master_log).to_csv(csv_path, index=False)
    print(f"\n✅ SUCCESS! Generated sequences saved to {BASE_OUTPUT_DIR}")
    print(f"✅ Metadata saved to {csv_path}")

if __name__ == "__main__":
    generate_dataset(num_videos_to_test=100)