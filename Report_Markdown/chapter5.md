# CHAPTER 5: EXPERIMENTAL RESULTS AND COMPARATIVE ANALYSIS

## 5.1 Overview of Findings
Our experiments across 60,000 frames of driving data reveal a systematic failure of single-stage object detectors under temporal environmental transitions. Despite the architectural differences between the 2023 YOLOv8 and the 2026 YOLO26, both models exhibited what we define as **Infinite Algorithmic Hysteresis**. This means that once the model's feature maps collapsed under peak shock intensity ($T_{peak}$), the tracking accuracy never returned to its baseline state, effectively rendering the vehicle "blind" for the remainder of the drive.

## 5.2 Comparative Analysis of Environmental Failures
The following table summarizes the average percentage drop in True Recall across all 100 video sequences once peak intensity was achieved.

| Condition | YOLOv8 Drop | YOLO26 Drop | Variance |
|-----------|-------------|-------------|----------|
| Sudden Glare | -64.8% | -61.6% | +3.2% |
| Sudden Fog | -58.3% | -56.0% | +2.3% |
| Motion Blur | -56.4% | -53.7% | +2.7% |
| Heavy Rain | -49.1% | -46.2% | +2.9% |

### 5.2.1 Deep-Dive: Sudden Glare (Tunnel Exit Simulation)
Sudden glare proved to be the most lethal vulnerability. As shown in the data, YOLOv8 experienced a catastrophic **64.8% drop** in its ability to recall vehicles. Physically, this corresponds to the saturation of the CMOS sensor which erases the "sharp edges" that convolutional kernels depend on. 
Interestingly, the brand-new YOLO26 model, despite its Nodal-Solver optimizations and NMS-free design, only improved this by 3.2%. This validates our hypothesis of **Architectural Invariance**: the failure is rooted in the physics of frame-isolated convolution, which no optimizer can fix.

### 5.2.2 Volumetric Fog Analysis
Under fog conditions, the models maintained a steady baseline until $T_{start} = 50$. As the $S(t)$ intensity scaled up, the True Recall dropped from a mean of 0.20 to less than 0.08. Fog acts as a low-pass filter, occluding depths and making distant vehicles invisible. The failure here was more gradual than glare but equally permanent within our test window.

### 5.2.3 Motion Blur and Vibrational Instability
Motion blur induced a **56.4% loss** in tracking recall. This is particularly dangerous for Edge AI, as it simulates the mechanical shock of a vehicle hitting a pothole or hard-braking. The resulting "smearing" of pixels destroys the spatial coherence of the image, leading the AI to lose centroids of vehicles it was previously tracking perfectly.

## 5.3 Recovery Latency ($L_{rec}$) Insights
For nearly all 4 conditions, $L_{rec}$ was recorded as $\infty$.
- **Baseline Recall**: ~0.20 (BDD100K universal average).
- **Post-Shock Recall**: ~0.07.
Because the recall never crossed the 80% restoration threshold ($\tau = 0.16$), the models technically never "recovered" from the shock. For an autonomous braking system, this means a 15-frame flicker of glare could lead to a permanent failure to see the car 5 meters ahead.

## 5.4 Visualization of Perception Collapse
The figures generated in Phase 3 clarify the "Threshold of Blindness."
- **Fig 1**: Tracking Failure under Glare (The 64.8% permanent drop).
- **Fig 2**: Sustained Perception Failure under Fog (The 58.3% drop).
These charts illustrate that while the environment eventually stabilizes at $T_{peak} = 65$, the AI's internal representation remains shattered for the subsequent 85 frames of the sequence.

## 5.5 Interpretation of the "Variance"
The consistent ~3% improvement seen in YOLO26 across all conditions is attributed to its **MuSGD solver**. By removing the heuristic NMS post-sorting, the model is slightly more "elastic" in handling noise. However, this marginal gain is negligible given the overall >50% failure rate, proving that simply upgrading the detector generation is insufficient for ADAS safety in transitional weather.
