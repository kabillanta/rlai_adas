import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

# --- 1. SETUP ---
INPUT_CSV = r".\ADAS_Research\yolo_benchmark_results.csv"
GRAPH_DIR = r".\ADAS_Research\graphs"
os.makedirs(GRAPH_DIR, exist_ok=True)

print("📊 Loading Benchmark Data...")
df = pd.read_csv(INPUT_CSV)

CONDITIONS = ['glare', 'blur', 'rain', 'fog']
T_START, T_PEAK = 50, 65

# --- 2. THE MATHEMATICAL ANALYSIS ---
def calculate_recovery_latency(condition_df, baseline_threshold=0.95):
    """Calculates exactly how many frames the AI was blind."""
    # 1. Establish the 'Normal' Baseline (Frames 0 to 49)
    baseline_conf = condition_df[condition_df['frame_id'] < T_START]['avg_confidence'].mean()
    target_recovery = baseline_conf * baseline_threshold
    
    # 2. Find the drop
    degraded_frames = condition_df[condition_df['frame_id'] >= T_START]
    
    l_rec = None
    for _, row in degraded_frames.iterrows():
        # If the weather hit and confidence dropped below 95% of normal
        if row['avg_confidence'] < target_recovery:
            # Start counting latency
            drop_frame = row['frame_id']
            # Look forward to find when it recovers
            recovery_slice = degraded_frames[degraded_frames['frame_id'] > drop_frame]
            recovered = recovery_slice[recovery_slice['avg_confidence'] >= target_recovery]
            
            if not recovered.empty:
                l_rec = recovered.iloc[0]['frame_id'] - T_START
            break # Found the latency, stop searching
            
    return baseline_conf, l_rec

# --- 3. GENERATE ACADEMIC GRAPHS ---
print("📈 Generating Publication-Ready Graphs...")

for condition in CONDITIONS:
    # Filter data for this specific weather condition
    cond_df = df[df['condition'] == condition]
    
    # Average the performance across all 5 test videos, ignoring text strings!
    avg_df = cond_df.groupby('frame_id').mean(numeric_only=True).reset_index()
    
    baseline, l_rec = calculate_recovery_latency(avg_df)
    
    plt.figure(figsize=(10, 5))
    
    # Plot 1: YOLO Confidence (The AI's Vision)
    plt.plot(avg_df['frame_id'], avg_df['avg_confidence'], 
             label='YOLOv8-n Confidence', color='#1f77b4', linewidth=2.5)
    
    # Plot 2: Weather Intensity (The Prank)
    plt.fill_between(avg_df['frame_id'], 0, avg_df['weather_intensity'], 
                     color='#ff7f0e', alpha=0.15, label=f'Intensity ({condition.capitalize()})')
    
    # Academic Markers
    plt.axvline(x=T_START, color='red', linestyle='--', alpha=0.7, label='Transition Start')
    if l_rec:
        plt.axvline(x=T_START + l_rec, color='green', linestyle=':', linewidth=2, 
                    label=f'Recovery Frame (+{int(l_rec)} frames)')
        print(f"👉 {condition.upper()}: Baseline={baseline:.2f}, L_rec={int(l_rec)} frames")
    else:
        print(f"👉 {condition.upper()}: Baseline={baseline:.2f}, AI completely failed to recover.")

    # Graph Formatting
    plt.title(f"ADAS Degradation & Recovery Latency Under Sudden {condition.capitalize()}", fontsize=14, pad=15)
    plt.xlabel("Frame Sequence", fontsize=12)
    plt.ylabel("Average Confidence Score", fontsize=12)
    plt.ylim(0, 1.05)
    plt.legend(loc='lower left')
    plt.grid(True, linestyle='--', alpha=0.6)
    
    # Save high-res for the paper
    save_path = os.path.join(GRAPH_DIR, f"fig_{condition}_latency.png")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

print(f"\n✅ SUCCESS! All graphs saved to {GRAPH_DIR}")