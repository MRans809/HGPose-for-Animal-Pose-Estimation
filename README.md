#  HGPose: Geometry-Aware Part Discovery and Hybrid Graph Refinement for Animal Pose Estimation

## Introduction
Animal Pose Estimation (APE) is challenging due to interspecies morphological variance, occlusions, and limited annotated data. Existing methods often rely on fixed skeletal topologies or purely appearance-driven modeling, which limits cross-species generalization and structural consistency.

**HGPose** is a graph-based animal pose estimation framework that integrates **geometry-aware part discovery** and **hybrid graph** refinement. It jointly models anatomical structural priors and dynamic semantic relationships to improve robustness under occlusion and cross-species variation. And it leverages geometric relationships among keypoints to enforce spatial coherence and enhance structural consistency during pose inference.

The framework of the proposed method:
<img width="960" height="540" alt="HGPose" src="https://github.com/user-attachments/assets/83c69494-8682-4557-96bc-0f426de8c24b" />

