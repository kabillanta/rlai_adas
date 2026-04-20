# CHAPTER 4: SYSTEM DESIGN AND IMPLEMENTATION

## 4.1 System Architecture
The implementation of the ADAS perception benchmarking system is modular, designed for reproducibility and scalability. The system is divided into four functional modules:

### 4.1.1 Dataset Processing Module
This module is responsible for the extraction and filtering of the BDD100K dataset. Given the 100,000 video sequences available, we filtered for 100 high-quality continuous sequences that strictly contained vehicle classes (car, bus, truck). This ensured that our benchmark was not diluted by rare objects (e.g., traffic cones or strollers) and focused on the core safety-critical entities in a driving scene.

### 4.1.2 Parametric Temporal Shock Engine
Written in Python using the `Albumentations` library, this module applies the mathematical disturbances described in Chapter 3. It operates as a frame-by-frame transformation engine, applying the quadratic scaling $S(t)$ to achieve the smooth, high-gradient transitions required for the study.

### 4.1.3 Real-Time Inference Module
This module carries out the object detection tasks. It utilizes the `Ultralytics` framework to load the YOLOv8-nano and YOLO26-nano weights. The module is optimized for CUDA-enabled hardware, utilizing FP16 precision to mimic the production environment of an automotive edge controller.

### 4.1.4 Analytics and Visualization Module
Once inference is complete, this module cross-references the predicted bounding boxes with the Berkeley DeepDrive ground-truth annotations (`mot_labels.csv`). It calculates the IoU for every predicted box and aggregates the findings into the temporal Recall and Latency metrics.

## 4.2 Software Stack
The development environment was built upon a robust open-source stack to ensure mathematical transparency and hardware acceleration.
- **Languages**: Python 3.12+ 
- **Libraries**:
    - `PyTorch`: For neural network execution and CUDA acceleration.
    - `Ultralytics`: For YOLOv8/YOLO26 model management.
    - `Albumentations`: For technically accurate photometric perturbations.
    - `OpenCV-Python`: For video frame manipulation and BGR-RGB conversions.
    - `Pandas & Matplotlib`: For large-scale data analysis and graph generation.

## 4.3 Hardware Architecture and Profiling
To maintain practical relevance, all experiments were conducted on a hardware setup that mirrors the computational ceilings of high-end automotive edge platforms (like the NVIDIA Orin or Tesla HW4).

### 4.3.1 Hardware Specifications
- **GPU**: NVIDIA GeForce RTX 4060 (Lovelace Architecture).
- **VRAM**: 8GB GDDR6 (Utilized for parallel batch inference).
- **Driver**: CUDA 12.1 with cuDNN acceleration.

### 4.3.2 Computational Deadline Profiling
A critical part of our implementation was proving that the failures observed were **algorithmic**, not hardware-based. In autonomous driving, a system must process 30 frames per second (FPS), which equates to a **33.3 ms per frame** processing budget.
- **YOLOv8-nano Inference Latency**: 11.73 ms per frame.
- **YOLO26-nano Inference Latency**: 10.95 ms per frame.
Operating at roughly **3x the required speed**, these metrics prove that the "Temporal Blindness" observed in our results is a fundamental architectural failure of the neural network's feature extraction, not a result of hardware lag.

## 4.4 The Data Pipeline
The execution was categorized into three distinct phases:
1. **Phase 1: Synthetic Corruption**: Generating 400 unique test sequences (100 videos $\times$ 4 conditions).
2. **Phase 2: Benchmark Execution**: Running 60,000 frames of inference and logging confidence scores.
3. **Phase 3: Recall Grading**: Applying the 0.50 IoU threshold against ground truth to generate the final performance curves.
