# CHAPTER 2: LITERATURE REVIEW

## 2.1 The Evolution of Object Detection in Autonomous driving
The transition from classical computer vision to deep learning-based object detection has been the primary catalyst for the advancement of ADAS. Early systems relied on handcrafted features and sliding window approaches (e.g., Viola-Jones, HOG+SVM). However, the introduction of Convolutional Neural Networks (CNNs) revolutionized the field.

### 2.1.1 Two-Stage vs. One-Stage Detectors
Object detection models are generally categorized into two-stage and one-stage detectors.
- **Two-Stage Detectors (e.g., R-CNN, Faster R-CNN)**: These models first generate region proposals and then classify each region. While highly accurate, they are computationally expensive and often fail to meet the real-time requirements (30+ FPS) of automotive systems.
- **One-Stage Detectors (e.g., SSD, YOLO)**: These models treat object detection as a single regression problem, predicting bounding boxes and class probabilities directly from full images in one pass. This architecture is the backbone of most edge-deployed ADAS systems due to its superior speed-to-accuracy trade-off.

## 2.2 The YOLO Architecture Family
### 2.2.1 From YOLOv1 to YOLOv8
The YOLO (You Only Look Once) series, introduced by Joseph Redmon in 2016, redefined the one-stage detection paradigm. Each iteration has focused on improving the backbone (feature extraction), neck (feature fusion), and head (prediction).
- **YOLOv1-v3**: Established the grid-based prediction and Darknet backbones.
- **YOLOv4-v5**: Introduced "Bag of Freebies" (data augmentation) and "Bag of Specials" (mish activation, CSPDarknet).
- **YOLOv8 (2023)**: The current baseline for many industries. It utilizes a C2f (Cross-Stage Partial Bottleneck with two convolutions) module to enhance gradient flow and is anchor-free, which simplifies the prediction head and improves detection of diverse object shapes.

### 2.2.2 YOLO26: The Next-Gen SOTA
The 2026-gen YOLO26 architecture represents a paradigm shift toward **NMS-free (Non-Maximum Suppression-free)** detection. In traditional YOLO models, NMS is a post-processing step used to remove redundant bounding boxes. However, NMS is computationally heavy and can be a bottleneck during inference. YOLO26 utilizes an end-to-end architecture with **MuSGD (Multi-Gradient Stochastic Gradient Descent)** solvers, which optimizes the model for direct, clean predictions without needing heuristic post-processing.

## 2.3 Environmental Impacts on Computer Vision
The physics of how bad weather affects a camera sensor is a well-studied but often ignored aspect of AI robustness. 

### 2.3.1 Photometric Noise and Optical Scattering
Weather conditions like fog and rain introduce particles into the atmosphere that scatter light. This is mathematically modeled using the **Koschmieder Law**, which describes how atmospheric contrast decreases exponentially with distance. In digital sensors, this results in:
- **Contrast Occlusion**: The "boundary" between an object and its background disappears.
- **Optical Noise**: Water droplets on a lens cause refraction, creating "blobs" that AI might misinterpret as objects.

### 2.3.2 CMOS Sensor Latency and Saturation
A camera's CMOS sensor is not a perfect observer. When a car exits a tunnel, the sensor's **Auto-Exposure (AE)** algorithm takes several frames to adjust the ISO and gain. During this interval, the image is "blown out" or saturated. For an AI, this means the high-frequency edge gradients it relies on are completely erased, leading to what we call **Catastrophic Feature Map Collapse**.

## 2.4 Data-centric Benchmarking: The BDD100K Dataset
To study these effects, a diverse dataset is required. The Berkeley DeepDrive (BDD100K) dataset is the largest and most diverse open-source driving dataset available. It contains 100,000 video sequences of various weather conditions, times of day, and driving scenes. Unlike the KITTI dataset, which is mostly filmed in clear German weather, BDD100K includes complex scenarios like Manhattan traffic during rain and mountain roads in fog, making it ideal for temporal robustness studies.

## 2.5 Related Works in Temporal Robustness
Recent research has begun to explore the "temporal" aspect of detection.
- **GRUs and LSTMs**: Some researchers have tried to add Recurrent Neural Networks (RNNs) to the YOLO neck to give the model "memory." While this improves $L_{rec}$, it significantly increases latency, often pushing it beyond the 33.3ms threshold.
- **Sensor Fusion**: Combining Vision with LiDAR or Radar is the standard approach for Level 4/5 autonomy. However, for Level 2+ ADAS (which relies primarily on cameras), solving the "Vision Blindness" problem is still the primary research frontier.

This research builds upon these works by focusing specifically on the **Hysteresis** effect—the delay in recovery—which has been largely neglected in current literature.
