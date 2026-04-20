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


import os
import torch
from ultralytics import YOLO
import pandas as pd
import numpy as np
from tqdm import tqdm

# --- 1. SETUP & HARDWARE ---
print("🤖 Loading YOLOv8-nano...")
# This will automatically download the lightweight weights file (takes 2 seconds)
model = YOLO("yolov8n.pt") 

# Force the script to utilize your RTX 4060
device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
print(f"⚡ Hardware Accelerated on: {device}")

# --- 2. LOAD THE PHASE 1 DATA ---
# This path points to the spreadsheet you just generated
METADATA_PATH = r".\ADAS_Research\Dataset_Corrupted\master_transition_metadata.csv"
OUTPUT_PATH = r".\ADAS_Research\yolo_benchmark_results.csv"

print("📂 Reading transition metadata...")
try:
    df = pd.read_csv(METADATA_PATH)
except FileNotFoundError:
    print(f"❌ Could not find {METADATA_PATH}. Make sure Phase 1 finished successfully!")
    exit()

benchmark_logs = []

print("🚀 Starting High-Speed Inference Benchmarking...")

# --- 3. THE INFERENCE LOOP ---
# We use tqdm again for a nice progress bar
for index, row in tqdm(df.iterrows(), total=len(df), desc="Benchmarking Frames"):
    img_path = row['file_path']
    
    # Run YOLO tracking. persist=True tells the AI this is a video sequence.
    # verbose=False stops YOLO from spamming your terminal with text.
    results = model.track(img_path, persist=True, device=device, verbose=False)[0]
    
    # Extract the AI's confidence scores for all objects it found
    conf_scores = results.boxes.conf.cpu().numpy()
    
    if len(conf_scores) > 0:
        avg_conf = np.mean(conf_scores)
        max_conf = np.max(conf_scores)
        objects_detected = len(conf_scores)
    else:
        # The AI went completely blind
        avg_conf = 0.0
        max_conf = 0.0
        objects_detected = 0

    # Get the exact hardware latency in milliseconds
    inference_speed_ms = results.speed['inference']

    # Log the exact performance for this specific frame
    benchmark_logs.append({
        "video_id": row['video_id'],
        "condition": row['condition'],
        "frame_id": row['frame_id'],
        "weather_intensity": row['intensity'],
        "objects_detected": objects_detected,
        "avg_confidence": round(avg_conf, 4),
        "max_confidence": round(max_conf, 4),
        "latency_ms": round(inference_speed_ms, 2)
    })

# --- 4. SAVE THE PAPER'S RAW DATA ---
print("\n💾 Saving benchmark results...")
results_df = pd.DataFrame(benchmark_logs)
results_df.to_csv(OUTPUT_PATH, index=False)

print(f"✅ SUCCESS! Benchmarking complete. Raw data saved to {OUTPUT_PATH}")



import os
import torch
import pandas as pd
import numpy as np
from ultralytics import YOLO
from tqdm import tqdm

# --- 1. SETUP PATHS ---
METADATA_PATH = r".\ADAS_Research\Dataset_Corrupted\master_transition_metadata.csv"
OUTPUT_PATH = r".\ADAS_Research\yolo_recall_results.csv"

# ⚠️ UPDATE THIS LINE to the exact path of your BDD100K CSV Answer Key
GROUND_TRUTH_CSV = r"D:\College\JU\PCL\2026\mot_labels.csv"

# --- 2. THE MATHEMATICAL OVERLAP (IoU) FUNCTION ---
def calculate_iou(boxA, boxB):
    """Calculates exactly how much the AI's box overlaps the true car."""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)
    if interArea == 0: return 0.0

    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    return interArea / float(boxAArea + boxBArea - interArea)

# --- 3. WAKE UP THE AI & ANSWER KEY ---
print("🤖 Loading YOLOv8-nano onto RTX 4060...")
model = YOLO("yolov8n.pt")
device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

print("📂 Loading the Berkeley Answer Key (This might take a few seconds)...")
gt_df = pd.read_csv(GROUND_TRUTH_CSV)
# Filter Answer Key for vehicles only (ignore traffic lights, signs, etc.)
gt_df = gt_df[gt_df['category'].isin(['car', 'bus', 'truck'])]

print("📂 Loading generated image metadata...")
test_df = pd.read_csv(METADATA_PATH)

benchmark_logs = []

print("🚀 Starting True Recall Benchmarking...")

# --- 4. THE INFERENCE & GRADING LOOP ---
for index, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Grading AI"):
    img_path = row['file_path']
    vid_id = row['video_id']
    frame_id = row['frame_id']
    
    # 1. Ask the Answer Key what is actually in this specific frame
    # BDD100K Answer Keys usually store the frameIndex as an integer or string like '0000001'
    # We match the video name and the frame index.
    true_objects = gt_df[(gt_df['videoName'] == vid_id) & (gt_df['frameIndex'] == frame_id)]
    
    gt_boxes = []
    for _, obj in true_objects.iterrows():
        gt_boxes.append([obj['box2d.x1'], obj['box2d.y1'], obj['box2d.x2'], obj['box2d.y2']])
    
    # 2. Ask YOLO what it sees
    results = model(img_path, device=device, verbose=False)[0]
    
    # COCO classes for vehicles: 2 (car), 5 (bus), 7 (truck)
    pred_boxes = []
    for box, cls in zip(results.boxes.xyxy.cpu().numpy(), results.boxes.cls.cpu().numpy()):
        if int(cls) in [2, 5, 7]: 
            pred_boxes.append(box)

    # 3. Grade the AI (Calculate True Positives)
    true_positives = 0
    matched_preds = set()
    
    for gt_box in gt_boxes:
        best_iou = 0
        best_pred_idx = -1
        
        for i, pred_box in enumerate(pred_boxes):
            if i in matched_preds: continue
            iou = calculate_iou(gt_box, pred_box)
            if iou > best_iou:
                best_iou = iou
                best_pred_idx = i
                
        # If the AI's box overlapped the Answer Key by more than 50%, it's a pass
        if best_iou >= 0.50:
            true_positives += 1
            matched_preds.add(best_pred_idx)

    # 4. Calculate Final Recall
    total_actual_cars = len(gt_boxes)
    if total_actual_cars > 0:
        recall = true_positives / total_actual_cars
    else:
        # If there were no cars in the Answer Key, we skip math to avoid dividing by zero
        recall = 1.0 

    # Log the exact grades
    benchmark_logs.append({
        "video_id": vid_id,
        "condition": row['condition'],
        "frame_id": frame_id,
        "weather_intensity": row['intensity'],
        "true_cars_present": total_actual_cars,
        "ai_cars_found": true_positives,
        "recall": round(recall, 4)
    })

# --- 5. SAVE THE FINAL GRADES ---
print("\n💾 Saving Recall Results...")
results_df = pd.DataFrame(benchmark_logs)
results_df.to_csv(OUTPUT_PATH, index=False)
print(f"✅ SUCCESS! True Recall data saved to {OUTPUT_PATH}")


import pandas as pd
import matplotlib.pyplot as plt
import os

# --- 1. SETUP PATHS ---
INPUT_CSV = r".\ADAS_Research\yolo_recall_results_FINAL.csv"
GRAPH_DIR = r".\ADAS_Research\final_publication_graphs"
os.makedirs(GRAPH_DIR, exist_ok=True)

print("📊 Loading Master Benchmark Data (60,000 Frames)...")
df = pd.read_csv(INPUT_CSV)

CONDITIONS = ['glare', 'blur', 'rain', 'fog']
T_START, T_PEAK = 50, 65

print("\n🔬 EXTRACTING FINAL ACADEMIC METRICS...")
print("-" * 50)

# Set clean academic style for the plots
plt.rcParams.update({'font.size': 12, 'font.family': 'sans-serif'})

for condition in CONDITIONS:
    # Isolate data for the specific condition
    cond_df = df[df['condition'] == condition]
    
    # Average Recall across all 100 videos frame-by-frame
    avg_df = cond_df.groupby('frame_id').mean(numeric_only=True).reset_index()
    
    # --- CALCULATE THE CORE METRICS ---
    baseline_recall = avg_df[avg_df['frame_id'] < T_START]['recall'].mean()
    post_shock_recall = avg_df[avg_df['frame_id'] >= T_PEAK]['recall'].mean()
    degradation_percent = ((baseline_recall - post_shock_recall) / baseline_recall) * 100
    
    print(f"👉 {condition.upper()} RESULTS:")
    print(f"   • Baseline Recall:     {baseline_recall:.4f}")
    print(f"   • Post-Shock Recall:   {post_shock_recall:.4f}")
    print(f"   • Vision Loss (Drop): -{degradation_percent:.1f}%\n")
    
    # --- GENERATE THE GRAPH ---
    plt.figure(figsize=(11, 6))
    
    # Plot True Recall
    plt.plot(avg_df['frame_id'], avg_df['recall'], 
             label='Mean True Recall (100 Videos)', color='#d62728', linewidth=2.5, zorder=5)
    
    # Plot Weather Transition Intensity
    plt.fill_between(avg_df['frame_id'], 0, avg_df['weather_intensity'] * max(baseline_recall, 0.3), 
                     color='#7f7f7f', alpha=0.15, label=f'Transition Intensity ({condition.capitalize()})', zorder=1)
    
    # Academic Markers
    plt.axvline(x=T_START, color='black', linestyle='--', alpha=0.8, label='Transition Onset ($T_{start}$)', zorder=2)
    plt.axhline(y=baseline_recall, color='blue', linestyle=':', alpha=0.6, label=f'Baseline ({baseline_recall:.2f})', zorder=2)
    plt.axhline(y=post_shock_recall, color='purple', linestyle='-.', alpha=0.8, label=f'Post-Shock ({post_shock_recall:.2f})', zorder=2)
    
    # Shaded "Loss" Area
    plt.fill_between(avg_df['frame_id'], post_shock_recall, baseline_recall, where=(avg_df['frame_id'] >= T_PEAK),
                     color='red', alpha=0.1, label=f'Permanent Tracking Loss (-{degradation_percent:.1f}%)', zorder=1)

    # Formatting for IEEE/Conference standards
    plt.title(f"Sustained Perception Failure Under Sudden {condition.capitalize()}", fontsize=15, pad=15)
    plt.xlabel("Frame Sequence (Temporal)", fontsize=13)
    plt.ylabel("Average Recall Rate (IoU > 0.50)", fontsize=13)
    
    plt.ylim(0, max(0.4, baseline_recall + 0.1)) 
    
    # --- THE LEGEND FIX ---
    # Create the legend first, then set its zorder so it floats on top of everything
    leg = plt.legend(loc='upper right', frameon=True, facecolor='white', framealpha=0.95, edgecolor='gray', shadow=True)
    leg.set_zorder(10)
    
    plt.grid(True, linestyle='--', alpha=0.4, zorder=0)
    
    # Save as high-res PNG
    save_path = os.path.join(GRAPH_DIR, f"final_failure_{condition}.png")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

print("-" * 50)
print(f"🚀 ALL FINAL GRAPHS SAVED TO: {GRAPH_DIR}")

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

# --- 1. SETUP ---
# Pointing to the NEW Answer Key graded data
INPUT_CSV = r".\ADAS_Research\yolo_recall_results.csv"
GRAPH_DIR = r".\ADAS_Research\graphs_recall"
os.makedirs(GRAPH_DIR, exist_ok=True)

print("📊 Loading True Recall Data...")
df = pd.read_csv(INPUT_CSV)

CONDITIONS = ['glare', 'blur', 'rain', 'fog']
T_START, T_PEAK = 50, 65

# --- 2. THE L_REC LATENCY MATH ---
def calculate_recovery_latency(condition_df, baseline_threshold=0.80):
    """Calculates how many frames the AI failed to track physical cars."""
    # 1. Establish the 'Normal' Baseline Recall (Frames 0 to 49)
    baseline_recall = condition_df[condition_df['frame_id'] < T_START]['recall'].mean()
    # We set recovery threshold to 80% of baseline because Recall is much harsher than Confidence
    target_recovery = baseline_recall * baseline_threshold
    
    # 2. Find the drop
    degraded_frames = condition_df[condition_df['frame_id'] >= T_START]
    
    l_rec = None
    for _, row in degraded_frames.iterrows():
        if row['recall'] < target_recovery:
            drop_frame = row['frame_id']
            recovery_slice = degraded_frames[degraded_frames['frame_id'] > drop_frame]
            recovered = recovery_slice[recovery_slice['recall'] >= target_recovery]
            
            if not recovered.empty:
                l_rec = recovered.iloc[0]['frame_id'] - T_START
            break
            
    return baseline_recall, l_rec

# --- 3. GENERATE THE FINAL PUBLICATION GRAPHS ---
print("📈 Generating True Recall Publication Graphs...")

for condition in CONDITIONS:
    cond_df = df[df['condition'] == condition]
    
    # Average the recall across all videos to find the universal failure rate
    avg_df = cond_df.groupby('frame_id').mean(numeric_only=True).reset_index()
    
    baseline, l_rec = calculate_recovery_latency(avg_df)
    
    plt.figure(figsize=(10, 5))
    
    # Plot 1: True Recall (The AI's Physical Accuracy)
    plt.plot(avg_df['frame_id'], avg_df['recall'], 
             label='True Recall (IoU > 50%)', color='#d62728', linewidth=2.5) # Red for danger
    
    # Plot 2: Weather Intensity
    plt.fill_between(avg_df['frame_id'], 0, avg_df['weather_intensity'], 
                     color='#7f7f7f', alpha=0.2, label=f'Intensity ({condition.capitalize()})')
    
    # Academic Markers
    plt.axvline(x=T_START, color='black', linestyle='--', alpha=0.7, label='Transition Start')
    if l_rec:
        plt.axvline(x=T_START + l_rec, color='green', linestyle=':', linewidth=2, 
                    label=f'Recovery Frame (+{int(l_rec)} frames)')
        print(f"👉 {condition.upper()}: Baseline Recall={baseline:.2f}, True Blindness = {int(l_rec)} frames")
    else:
        print(f"👉 {condition.upper()}: Baseline Recall={baseline:.2f}, AI completely failed to recover.")

    # Graph Formatting
    plt.title(f"Critical Safety Failure: True Recall Degradation Under Sudden {condition.capitalize()}", fontsize=14, pad=15)
    plt.xlabel("Frame Sequence (Time)", fontsize=12)
    plt.ylabel("Average Recall (Vehicles Tracked)", fontsize=12)
    plt.ylim(0, 1.05)
    plt.legend(loc='upper right')
    plt.grid(True, linestyle='--', alpha=0.6)
    
    # Save high-res for the paper
    save_path = os.path.join(GRAPH_DIR, f"fig_{condition}_true_recall.png")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

print(f"\n✅ SUCCESS! All True Recall graphs saved to {GRAPH_DIR}")