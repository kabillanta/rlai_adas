import matplotlib.pyplot as plt
import numpy as np

# Exact Data from your scripts
v8_drops = [64.8, 58.3, 56.4, 49.1] 
v26_drops = [61.6, 56.0, 53.7, 46.2] 

labels = ['Glare', 'Fog', 'Blur', 'Rain']
x = np.arange(len(labels))
width = 0.35

fig, ax = plt.subplots(figsize=(8, 5))
rects1 = ax.bar(x - width/2, v8_drops, width, label='YOLOv8 (2023)', color='#e74c3c')
rects2 = ax.bar(x + width/2, v26_drops, width, label='YOLO26 (2026)', color='#3498db')

ax.set_ylabel('Recall Degradation (%)', fontweight='bold')
ax.set_title('Cross-Generational Vulnerability to Environmental Shock', fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(labels, fontweight='bold')
ax.legend()
ax.grid(axis='y', linestyle='--', alpha=0.7)

for rects in [rects1, rects2]:
    for rect in rects:
        height = rect.get_height()
        ax.annotate(f'-{height}%',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),  # 3 points vertical offset
                    textcoords="offset points",
                    ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.savefig("yolo_comparison_chart.jpg", dpi=300)
print("✅ Comparison chart saved successfully as 'yolo_comparison_chart.jpg'!")