import os
import torch
import pandas as pd
import numpy as np
from ultralytics import YOLO
from tqdm import tqdm

# --- 1. SETUP PATHS ---
METADATA_PATH = r".\ADAS_Research\Dataset_Corrupted\master_transition_metadata.csv"
OUTPUT_PATH = r".\ADAS_Research\yolo_recall_results_FINAL.csv"
GROUND_TRUTH_CSV = r"D:\College\JU\PCL\2026\mot_labels.csv" # Ensure this is your correct filename

# --- 2. IoU CALCULATION ---
def calculate_iou(boxA, boxB):
    xA, yA = max(boxA[0], boxB[0]), max(boxA[1], boxB[1])
    xB, yB = min(boxA[2], boxB[2]), min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    if interArea == 0: return 0.0
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return interArea / float(boxAArea + boxBArea - interArea)

# --- 3. LOAD CORE ASSETS ---
print("🤖 Loading YOLOv8-nano onto RTX 4060...")
model = YOLO("yolov8n.pt")
device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

print("📂 Indexing Berkeley Answer Key...")
gt_df = pd.read_csv(GROUND_TRUTH_CSV)
gt_df = gt_df[gt_df['category'].isin(['car', 'bus', 'truck'])]
gt_grouped = {name: group for name, group in gt_df.groupby('videoName')}

print("📂 Loading 100-video metadata...")
test_df = pd.read_csv(METADATA_PATH)

# --- RESUME LOGIC ---
benchmark_logs = []
start_index = 0
if os.path.exists(OUTPUT_PATH):
    existing_df = pd.read_csv(OUTPUT_PATH)
    benchmark_logs = existing_df.to_dict('records')
    start_index = len(benchmark_logs)
    print(f"⏩ Resuming from frame {start_index}...")

print(f"🚀 Processing frames {start_index} to 60,000...")

# --- 4. THE EVALUATION LOOP ---
pbar = tqdm(test_df.iloc[start_index:].iterrows(), total=len(test_df)-start_index, desc="Grading AI Accuracy")

for index, row in pbar:
    img_path = row['file_path']
    vid_id = row['video_id']
    frame_id = row['frame_id']
    
    if index % 100 == 0:
        pbar.set_postfix_str(f"Video: {vid_id[:8]}... | Frame: {frame_id}")

    # FIX: Handle cases where the video has no ground truth entries
    gt_boxes = []
    if vid_id in gt_grouped:
        vid_gt = gt_grouped[vid_id]
        true_objects = vid_gt[vid_gt['frameIndex'] == frame_id]
        # This part was the crasher - now safe
        if not true_objects.empty:
            gt_boxes = [[obj['box2d.x1'], obj['box2d.y1'], obj['box2d.x2'], obj['box2d.y2']] for _, obj in true_objects.iterrows()]
    
    results = model.track(img_path, persist=True, device=device, verbose=False)[0]
    
    pred_boxes = []
    if results.boxes:
        for box, cls in zip(results.boxes.xyxy.cpu().numpy(), results.boxes.cls.cpu().numpy()):
            if int(cls) in [2, 5, 7]: pred_boxes.append(box)

    true_positives = 0
    matched_preds = set()
    for gt_box in gt_boxes:
        best_iou, best_pred_idx = 0, -1
        for i, pred_box in enumerate(pred_boxes):
            if i in matched_preds: continue
            iou = calculate_iou(gt_box, pred_box)
            if iou > best_iou:
                best_iou, best_pred_idx = iou, i
        if best_iou >= 0.50:
            true_positives += 1
            matched_preds.add(best_pred_idx)

    recall = true_positives / len(gt_boxes) if len(gt_boxes) > 0 else 1.0

    benchmark_logs.append({
        "video_id": vid_id, "condition": row['condition'], "frame_id": frame_id,
        "weather_intensity": row['intensity'], "true_cars": len(gt_boxes),
        "ai_cars": true_positives, "recall": round(recall, 4)
    })

    # Autosave every 1000 frames so you NEVER lose progress again
    if len(benchmark_logs) % 1000 == 0:
        pd.DataFrame(benchmark_logs).to_csv(OUTPUT_PATH, index=False)

# --- 5. FINAL SAVE ---
pd.DataFrame(benchmark_logs).to_csv(OUTPUT_PATH, index=False)
print(f"✅ SUCCESS! 100% complete. Data at {OUTPUT_PATH}")