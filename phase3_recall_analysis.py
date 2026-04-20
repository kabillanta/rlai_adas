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