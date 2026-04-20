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