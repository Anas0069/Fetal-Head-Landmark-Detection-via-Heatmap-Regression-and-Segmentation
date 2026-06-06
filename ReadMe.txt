================================================================================
  ORIGIN MEDICAL — Fetal Head Biometry Landmark Detection Pipeline
  Author: Muhammed Anas | AI Research Intern Challenge
================================================================================

1. PROJECT OVERVIEW
-------------------
This project implements a complete deep learning pipeline for detecting four
fetal head biometry landmarks (BPD points A/C, OFD points B/D) on axial
ultrasound images. Part A uses heatmap regression CNNs; Part B uses
segmentation followed by geometric ellipse fitting to extract landmarks.

2. REQUIREMENTS
---------------
  Python 3.9+
  PyTorch 2.x
  OpenCV (opencv-python)
  albumentations
  tqdm
  matplotlib
  pandas
  numpy
  torchvision

  Install all dependencies:
    pip install torch torchvision opencv-python albumentations tqdm matplotlib pandas numpy

3. STEP-BY-STEP RUN INSTRUCTIONS
---------------------------------
  Run all commands from the Muhammed_Anas_Research/ root directory.

  Step 1 — Preprocess data and extract ground-truth landmarks:
    python task_1_landmark/Python_Script/Assets/preprocess.py

  Step 2 — Train Part A landmark models (one at a time):
    python task_1_landmark/Python_Script/Trainer.py --hypothesis 1
    python task_1_landmark/Python_Script/Trainer.py --hypothesis 2
    python task_1_landmark/Python_Script/Trainer.py --hypothesis 3
    (Training hypothesis 3 automatically runs compare_and_save_final())

  Step 3 — Evaluate best Part A model on test set:
    python task_1_landmark/Python_Script/Tester.py --hypothesis final --split test

  Step 4 — Train Part B segmentation models:
    python task_1_segmentation/Python_Script/Trainer.py --hypothesis 1
    python task_1_segmentation/Python_Script/Trainer.py --hypothesis 2
    (Training hypothesis 2 automatically runs compare_and_save_final())

  Step 5 — Evaluate best Part B model on test set:
    python task_1_segmentation/Python_Script/Tester.py --hypothesis final --split test

  Optional — Train all hypotheses at once:
    python task_1_landmark/Python_Script/Trainer.py --hypothesis 0
    python task_1_segmentation/Python_Script/Trainer.py --hypothesis 0

4. OUTPUT FILES
---------------
  data/landmarks.csv          Ground-truth landmarks (501 rows)
  data/splits.json            Fixed train/val/test split (350/75/76)
  data/viz_check/             5 random GT verification overlays

  task_1_landmark/Model_Weights/
    hypothesis_1_full_saved_model.pth
    hypothesis_2_full_saved_model.pth
    hypothesis_3_full_saved_model.pth
    hypothesis_final_full_saved_model.pth  (best by val MRE)

  task_1_segmentation/Model_Weights/
    hypothesis_1_full_saved_model.pth
    hypothesis_2_full_saved_model.pth
    hypothesis_final_full_saved_model.pth  (best by val MRE)

  outputs/part_a/hypothesis_{n}/   Landmark overlay images (pred + GT)
  outputs/part_b/hypothesis_{n}/   Mask + landmark overlay images

5. MODEL WEIGHT FILE DESCRIPTIONS
----------------------------------
  Part A — Heatmap Regression:
    hypothesis_1: U-Net with ResNet34 encoder, 4-channel heatmap output
    hypothesis_2: Spatial Configuration Network (Payer et al., MICCAI 2016)
    hypothesis_3: Attentive FPN with ResNet50 + SE attention
    hypothesis_final: Copy of best Part A model (lowest validation MRE)

  Part B — Segmentation:
    hypothesis_1: Standard U-Net (1→64→128→256→512 encoder)
    hypothesis_2: U-Net++ with nested dense skip connections
    hypothesis_final: Copy of best Part B model (lowest validation MRE)

  Each .pth file contains: model_state_dict, hypothesis id, best_val_loss

================================================================================
