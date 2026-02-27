#  HGPose: Geometry-Aware Part Discovery and Hybrid Graph Refinement for Animal Pose Estimation

## Introduction
Animal Pose Estimation (APE) is challenging due to interspecies morphological variance, occlusions, and limited annotated data. Existing methods often rely on fixed skeletal topologies or purely appearance-driven modeling, which limits cross-species generalization and structural consistency.

**HGPose** is a graph-based animal pose estimation framework that integrates **geometry-aware part discovery** and **hybrid graph** refinement. It jointly models anatomical structural priors and dynamic semantic relationships to improve robustness under occlusion and cross-species variation. And it leverages geometric relationships among keypoints to enforce spatial coherence and enhance structural consistency during pose inference.

The framework of the proposed method:

<img width="960" height="540" alt="HGPose" src="https://github.com/DYH809/HGPose-for-Animal-Pose-Estimation/blob/main/figs/HGPose.png" />

## Dependencies
· Python 3.8  
· PyTorch 1.9.0  
· NVIDIA GPU + CUDA  

```bash
conda create -n HGPose python=3.8
conda activate HGPose
# Install dependencies:
pip install -r requirements.txt
# Make libs:
cd ${POSE_ROOT}/lib
make
# Install COCOAPI
cd ${POSE_ROOT}/cocoapi/PythonAPI
# Install into global site-packages:
make install
# Alternatively, if you do not have write access to global site-packages:
python3 setup.py install --user
```

## Dataset Preparation
Please download the [AP-10K](https://github.com/AlexTheBad/AP-10K) and [AnimalPose](https://github.com/noahcao/animal-pose-dataset) datasets from their respective repositories and place them in the data/ directory.
Please refer to the original repository for detailed download links and data organization instructions.

## Training and Testing
### Training
Run the following scripts. The training configuration is in ```experiments/.```

```bash
CUDA_VISIBLE_DEVICES=0,1 python tools/train_hybridgraph.py --cfg experiments/ap10k/hgpose_w32_256x256.yaml
```

### Testing
Run the following scripts. The testing configuration is in ```experiments/.```

```bash
CUDA_VISIBLE_DEVICES=0,1 python tools/test_hybridgraph.py --cfg experiments/ap10k/hgpose_w32_256x256.yaml
```
