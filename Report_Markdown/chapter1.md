# Project Centric Learning (PCL) Phase 2 Report

**Title**: Evaluating Recovery Latency and Architectural Invariance in Vision-Based ADAS Under Temporal Shock

**Project Team No.**: 37
**Domain**: Computer Vision / AI Safety

**Team Members**:
1. Kabillan T A (23BTRCL048) - AIML B
2. Aditya Karan (23BTRCL249) - AIML B
3. Flavin C (23BTRCL185) - AIML B
4. Takur Charan Singh (23BTRCL235) - AIML D
5. TM Hari Krishna (23BTRCL085) - AIML D

**Project Guide**: Dr. Arvind K. S
**Department**: Computer Science and Engineering (AIML)
**Institution**: Jain Deemed-to-be University (JGI), Global Campus, Bengaluru

---

## Abstract

The existing safety standards for autonomous vehicles contain a grave blind spot: they treat dynamic environmental conditions as static variables. This common paradigm tests object detection models on single, isolated pictures of bad weather, essentially failing to consider the catastrophic time-based disruption a camera sensor experiences during abrupt changes, such as a vehicle leaving a dark tunnel and entering blinding sunlight. 

To reveal this weakness, we propose an innovative dynamic performance measurement framework that characterizes the Recovery Latency ($L_{rec}$) of edge-based vision structures. Applying a mathematical perturbation engine, we introduced exponential onsets of glare, volumetric fog, motion blur, and rain across 60,000 continuous frames of the BDD100K dataset. By comparing the YOLOv8-nano (2023) and the state-of-the-art YOLO26-nano (2026) architectures against human-verified ground truth, we expose a radical spatial tracking flaw characterized by infinite algorithmic hysteresis. 

Sudden glare induced a permanent 64.8% reduction in True Recall for YOLOv8. More importantly, this temporal blindness is an architectural property: even the NMS-free YOLO26 architecture experienced an irreversible 61.6% loss of tracking under sudden glare, alongside substantial tracking failures in fog (56.0%) and blur (53.7%). Moreover, dual-axis profiling demonstrates a “Confidence Illusion,” wherein internal confidence becomes deceptively stabilized in a matter of milliseconds even as physical tracking is permanently blinded. Mathematically demonstrating these empirical observations, our results point to a dire need for dynamic shock assessment in ADAS safety validation.

---

# CHAPTER 1: INTRODUCTION

## 1.1 Overview of ADAS and Autonomous Driving
Advanced Driver Assistance Systems (ADAS) have transitioned from being a luxury feature to a fundamental safety requirement in modern automotive engineering. These systems rely heavily on Computer Vision (CV) to perform critical tasks such as Lane Departure Warning (LDW), Adaptive Cruise Control (ACC), and Autonomous Emergency Braking (AEB). The efficacy of these tasks is predicated on the robustness of object detection models, which must operate with near-perfect reliability in diverse and rapidly changing environments.

The current industry standard for evaluating these models involves benchmarking against datasets like COCO, KITTI, and BDD100K. While these benchmarks are exhaustive in terms of object variety and static environmental conditions, they fundamentally operate on a frame-by-frame evaluation paradigm. This means a model's performance is measured by its ability to identify a car in a clear frame versus a rainy frame, but rarely how it handles the *transition* between the two.

## 1.2 Motivation: The Static Benchmarking Blind Spot
The motivation for this research stems from a critical realization: real-world driving is not a collection of static frames, but a continuous temporal sequence. When a vehicle travels at highway speeds (100 km/h), it covers approximately 27.7 meters per second. A sudden change in lighting—such as exiting a tunnel into bright sunlight or a sudden splash of rain on a camera lens—can induce what we term as a "Photometric Shock."

Current benchmarking methodologies ignore the "Algorithmic Hysteresis" that occurs during these transitions. Hysteresis, in this context, refers to the time-dependent nature of the neural network's internal state and its spatial feature maps. When a sensor experiences a sudden saturation of pixels (glare), the feature extraction layers of a convolutional neural network (CNN) can experience a "Catastrophic Collapse," where the spatial representation of objects is lost.

## 1.3 Problem Statement
The central problem identified in this research is the **Temporal Blindness** of modern edge-based object detectors. Despite achieving high mAP (mean Average Precision) on static datasets, models like YOLO (You Only Look Once) exhibit a sustained perception failure when subjected to high-gradient environmental shocks. 

Specifically, we address the following issues:
1. **The Recovery Gap**: There is no existing metric to quantify how long (in frames or milliseconds) an AI takes to re-establish tracking after an environmental shock.
2. **The Confidence Illusion**: Deep learning models often output high confidence scores even when their spatial localization (bounding box accuracy) is completely inaccurate.
3. **Architectural Invariance**: The industry assumption that newer architectures (like NMS-free models or better solvers) solve these robustness issues remains unverified.

## 1.4 Research Objectives
The primary objectives of this Phase 2 PCL project are as follows:
- **To develop a Parametric Temporal Shock Engine**: Capable of injecting mathematically governed disturbances (exponential ramps) into video sequences.
- **To quantify Recovery Latency ($L_{rec}$)**: By decoupling internal AI confidence from physical tracking accuracy using Intersection over Union (IoU) benchmarks against BDD100K ground truth.
- **To investigate the Confidence Illusion**: Profiling the disconnect between internal certainty and spatial reality.
- **To perform a Cross-Generational Evaluation**: Comparing the 2023 YOLOv8 baseline against the 2026 SOTA YOLO26 model.

## 1.5 Scope of the Project
This project focuses on the evaluation of "Nano-class" models for edge deployment. We utilize the BDD100K (Berkeley DeepDrive) dataset, focusing on vehicle classes (cars, buses, trucks). The disturbances modeled include:
- **Sensor Glare**: Simulating tunnel exit/entrance scenarios.
- **Volumetric Fog**: Progressively occluding depth and edge cues.
- **Motion Blur**: High-frequency mechanical vibration or sudden braking.
- **Sudden Rain**: Photometric noise from water droplets and occlusion.

The hardware scope is restricted to consumer-grade edge optimization (NVIDIA RTX 4060), ensuring that the findings are relevant for real-time automotive deployment windows (33.3ms per frame).
