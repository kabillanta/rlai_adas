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