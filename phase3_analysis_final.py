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