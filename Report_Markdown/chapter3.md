# CHAPTER 3: PROPOSED METHODOLOGY: THE PARAMETRIC TEMPORAL SHOCK ENGINE

## 3.1 Architectural Overview of the Spatial-Temporal Pipeline
Our proposed framework is designed to bridge the gap between static benchmarking and real-world dynamic stressors. The pipeline is composed of three primary phases:
1. **The Parametric Temporal Shock Engine**: Injecting mathematically governed disturbances into raw video data.
2. **Real-time Inference Benchmarking**: Processing the corrupted data through YOLOv8 and YOLO26 architectures.
3. **Algorithmic Hysteresis Profiling**: Cross-referencing predictions against ground truth to calculate $L_{rec}$.

## 3.2 The Mathematical Model of Temporal Shock
To simulate high-gradient transitions, we define a temporal intensity scaling function $S(t)$. Unlike standard data augmentation which is stochastic and discrete, our shock engine uses a **quadratic growth profile** to simulate the physical reality of a vehicle moving through a transition zone.

For any frame indexed at time $t$, the intensity $S(t)$ is defined as:

$$
S(t) = 
\begin{cases} 
0 & t < T_{start} \\
\left(\frac{t - T_{start}}{T_{peak} - T_{start}}\right)^2 & T_{start} \leq t \leq T_{peak} \\
1 & t > T_{peak}
\end{cases}
$$

Where:
- $T_{start}$ = Frame 50 (Onset of the environmental shock).
- $T_{peak}$ = Frame 65 (Maximum intensity saturation).
- This creates a **15-frame window** where the environment catastrophicallly degrades, simulating a vehicle speed of approx. 100 km/h.

## 3.3 Implementation of Photometric Transition Modes
We utilize the `Albumentations` and `OpenCV` libraries to implement four distinct failure modes, each driven by the $S(t)$ scalar.

### 3.3.1 Glare and Overexposure
This mode simulates exiting a dark tunnel into high noon sunlight. It is implemented by scaling the brightness and contrast ceilings:
- **Augmentation**: `A.RandomBrightnessContrast`
- **Math**: Brightness limit is set to $(0.5 \cdot S(t), 1.5 \cdot S(t))$. 
- **Effect**: Saturates pixel values to the point where high-frequency edge gradients are erased, blinding the convolutional kernels.

### 3.3.2 Volumetric Fog and Contrast Occlusion
Simulates sudden atmospheric scattering.
- **Augmentation**: `A.RandomFog`
- **Math**: Fog alpha $\alpha_{fog} = \min(1.0, 0.3 + (0.6 \cdot S(t)))$.
- **Effect**: Gradually reduces global contrast and occludes object boundaries, making background-foreground separation impossible.

### 3.3.3 Mechanical Motion Blur
Simulates sensor instability due to mechanical vibration or hard braking.
- **Augmentation**: `A.MotionBlur`
- **Math**: Kernel size $k = \max(3, \lfloor 25 \cdot S(t) \rfloor)$, constrained to odd integers.
- **Effect**: Smears spatial pixels, destroying the feature maps responsible for fine-grained object localization.

### 3.3.4 Sudden Downpour (Rain)
Simulates photometric noise from splashing water.
- **Augmentation**: `A.RandomRain`
- **Effect**: Injects refractive noise and sudden drop artifacts, disrupting the consistency of bounding box centroids.

## 3.4 Evaluation Metrics: $L_{rec}$ and True Recall
To quantify the "Recovery Latency," we must distinguish between the AI's internal certainty and its physical accuracy.

### 3.4.1 True Recall Rate $R(t)$
We define True Recall at frame $t$ as the fraction of physical vehicles successfully localized using an Intersection over Union (IoU) threshold of 0.50.

$$ R(t) = \frac{\sum TP(t)}{|B_{gt}(t)|} $$

Where $TP(t)$ is a True Positive and $B_{gt}(t)$ is the total ground truth bounding boxes in the BDD100K answer key.

### 3.4.2 Defining Recovery Latency $(L_{rec})$
$L_{rec}$ is the minimum number of frames required for the AI to return to a "safe" operating baseline (80% of its pre-shock performance $R_{base}$).

$$ L_{rec} = \min \{ \Delta t \mid R(T_{start} + \Delta t) \geq 0.80 \cdot R_{base} \} $$

In our experiments, if the model fails to recover within the observation window, $L_{rec}$ is recorded as $\infty$, indicating **Permanent Perception Failure**.
