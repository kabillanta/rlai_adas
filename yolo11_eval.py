import os
import torch
import pandas as pd
import numpy as np
import cv2
import threading
import queue
from ultralytics import YOLO
from tqdm import tqdm

# --- 1. SETUP PATHS ---
METADATA_PATH = r".\ADAS_Research\Dataset_Corrupted\master_transition_metadata.csv"
GROUND_TRUTH_CSV = r"D:\College\JU\PCL\2026\mot_labels.csv"
OUTPUT_PATH = r".\ADAS_Research\yolo26_full_results.csv"

# --- 2. FAST MATH: OVERLAP (IoU) ---
def calculate_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    if interArea == 0: return 0.0
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return interArea / float(boxAArea + boxBArea - interArea)

# --- 3. WAKE UP YOLO26 (AUTO-DOWNLOADS) ---
print("🤖 Downloading & Loading YOLO26-nano (January 2026 SOTA)...")
# Ultralytics will automatically pull the yolo26n.pt weights from their servers!
model = YOLO("yolo26n.pt") 
device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
print(f"⚡ Hardware Accelerated on: {device}")

# --- 4. THE PANDAS FIX (HASH MAP FOR O(1) LOOKUPS) ---
print("📂 Loading & Pre-compiling the Berkeley Answer Key...")
gt_df = pd.read_csv(GROUND_TRUTH_CSV)
gt_df = gt_df[gt_df['category'].isin(['car', 'bus', 'truck'])]

gt_dict = {}
for _, row in gt_df.iterrows():
    key = (row['videoName'], row['frameIndex'])
    box = [row['box2d.x1'], row['box2d.y1'], row['box2d.x2'], row['box2d.y2']]
    if key not in gt_dict:
        gt_dict[key] = []
    gt_dict[key].append(box)

print("📂 Loading generated image metadata...")
test_df = pd.read_csv(METADATA_PATH)

# --- 5. THE ASYNC DISK I/O FIX (RAM QUEUE) ---
print("⚙️ Booting up Asynchronous Image Loader...")
img_queue = queue.Queue(maxsize=200) # Keep 200 images pre-loaded in RAM

def image_loader_thread(df, q):
    for _, row in df.iterrows():
        img_path = row['file_path']
        img = cv2.imread(img_path)
        q.put((row, img))
    q.put(None) # Poison pill to signal we are done

loader = threading.Thread(target=image_loader_thread, args=(test_df, img_queue))
loader.daemon = True
loader.start()

benchmark_logs = []
print("🚀 Starting Lightning-Fast YOLO26 Inference...")

# --- 6. THE INFERENCE LOOP ---
for _ in tqdm(range(len(test_df)), desc="Testing YOLO26 (NMS-Free)"):
    item = img_queue.get()
    if item is None: break
    row, img = item
    
    vid_id = row['video_id']
    frame_id = row['frame_id']
    
    if img is None:
        print(f"\n⚠️ Skipped corrupted frame: {row['file_path']}")
        continue

    # Instant Ground Truth Lookup O(1)
    gt_boxes = gt_dict.get((vid_id, frame_id), [])
    
    try:
        # Pass the pre-loaded OpenCV image directly into YOLO
        results = model(img, device=device, verbose=False)[0]
        inference_speed_ms = results.speed['inference']
        
        pred_boxes, conf_scores = [], []
        
        if len(results.boxes) > 0:
            for box, cls, conf in zip(results.boxes.xyxy.cpu().numpy(), results.boxes.cls.cpu().numpy(), results.boxes.conf.cpu().numpy()):
                if int(cls) in [2, 5, 7]: 
                    pred_boxes.append(box)
                    conf_scores.append(conf)
                    
        avg_conf = np.mean(conf_scores) if len(conf_scores) > 0 else 0.0
            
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

        total_actual_cars = len(gt_boxes)
        recall = (true_positives / total_actual_cars) if total_actual_cars > 0 else 1.0

        benchmark_logs.append({
            "video_id": vid_id,
            "condition": row['condition'],
            "frame_id": frame_id,
            "weather_intensity": row['intensity'],
            "latency_ms": round(inference_speed_ms, 2),
            "avg_confidence": round(avg_conf, 4),
            "recall": round(recall, 4)
        })
        
    except Exception as e:
        print(f"\n⚠️ YOLO failed on frame {row['file_path']}: {e}")

# --- 7. SAVE ---
print("\n💾 Saving YOLO26 Results...")
pd.DataFrame(benchmark_logs).to_csv(OUTPUT_PATH, index=False)
print(f"✅ SUCCESS! YOLO26 data saved to {OUTPUT_PATH}")