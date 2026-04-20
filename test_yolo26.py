import pandas as pd

INPUT_CSV = r".\ADAS_Research\yolo26_full_results.csv"
print("📊 ANALYZING YOLO26 (SOTA 2026) PERFORMANCE...")

df = pd.read_csv(INPUT_CSV)
CONDITIONS = ['glare', 'fog', 'blur', 'rain']
T_START, T_PEAK = 50, 65

results = {}

for condition in CONDITIONS:
    cond_df = df[df['condition'] == condition]
    # Group by frame to get the average trend across all 100 videos
    avg_df = cond_df.groupby('frame_id').mean(numeric_only=True).reset_index()
    
    # Baseline is the average recall BEFORE the shock hits (Frames 0-49)
    baseline = avg_df[avg_df['frame_id'] < T_START]['recall'].mean()
    
    # Post-Shock is the average recall once the weather hits PEAK intensity (Frames 65+)
    post_shock = avg_df[avg_df['frame_id'] >= T_PEAK]['recall'].mean()
    
    # Calculate the percentage drop
    drop = ((baseline - post_shock) / baseline) * 100 if baseline > 0 else 0
    results[condition] = {"baseline": baseline, "post": post_shock, "drop": drop}
    
    print(f"👉 {condition.upper()}: Baseline: {baseline:.4f} | Post-Shock: {post_shock:.4f} | Drop: -{drop:.1f}%")

print("\n🚀 Analysis Complete. Paste these numbers to me!")