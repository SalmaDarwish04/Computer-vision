# Deep Vision: CNN + Transfer Learning

**CSE381/CSE5635 Computer Vision — Portfolio Milestone 3**  
**Selected capstone projects:** #13 Egyptian Crop Leaf-Disease Classifier, #14 Arabic OCR Character/Word Classifier, and #18 Medical Imaging Screening Classifier.

## Overview
This repository groups three image-classification applications under one deep-vision portfolio milestone. Each project has its own dataset, training, evaluation, and inference workflow. The projects use a pretrained MobileNetV2 backbone with a new classification head as a transfer-learning baseline.

> **Important:** This is a structured, runnable starter repository. The datasets and trained model weights are not included. Results must be generated after placing appropriately licensed datasets in the folders described below and running the training scripts. Do not report placeholder or unmeasured accuracy values.

## Projects

### Project 13 — Egyptian Crop Leaf-Disease Classifier
Classifies crop-leaf images into disease categories. The catalog recommends first comparing a classical color/texture + kNN baseline with a transfer-learned CNN. This starter provides the CNN workflow; the classical baseline can be added when the feature-extraction lab code is available.

**Dataset layout**
```text
project_13_crop_leaf/dataset/
  train/
    class_name_1/
    class_name_2/
  validation/
    class_name_1/
    class_name_2/
  test/
    class_name_1/
    class_name_2/
```
Use a PlantVillage-style dataset and, where possible, add locally captured leaf images. Keep the class names consistent across splits.

### Project 14 — Arabic OCR Character Classifier
Classifies individual segmented Arabic character images. The workflow binarizes/normalizes input images and trains a CNN transfer-learning classifier. The input to this starter is **one character per image**; connected-component segmentation and word reconstruction are separate extension steps.

**Dataset layout**
```text
project_14_arabic_ocr/dataset/
  train/
    character_label_1/
    character_label_2/
  validation/
    character_label_1/
    character_label_2/
  test/
    character_label_1/
    character_label_2/
```
Use a suitable public Arabic handwritten-character dataset (for example, AHCD or Hijja), after checking its license and label format. Ensure that the folder labels correctly represent the character classes.

### Project 18 — Medical Imaging Screening Classifier
Classifies medical images into dataset-defined categories, such as normal and abnormal. The catalog suggests transfer learning and evaluation with a confusion matrix, precision, and recall because medical datasets may be imbalanced.

**Dataset layout**
```text
project_18_medical_imaging/dataset/
  train/
    normal/
    abnormal/
  validation/
    normal/
    abnormal/
  test/
    normal/
    abnormal/
```
Choose one task/dataset (for example, APTOS diabetic-retinopathy grading or a chest X-ray dataset). Do not mix unrelated medical tasks in one model. This is an educational project, **not a diagnostic tool**; predictions must not be used for clinical decisions.

## Setup
```bash
git clone <your-github-repository-url>
cd Deep-Vision-CNN-Transfer-Learning
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Train and evaluate
Run each project from the repository root:
```bash
python project_13_crop_leaf/train.py
python project_13_crop_leaf/evaluate.py
python project_14_arabic_ocr/train.py
python project_14_arabic_ocr/evaluate.py
python project_18_medical_imaging/train.py
python project_18_medical_imaging/evaluate.py
```
Each script expects the dataset layout documented above. Trained weights and evaluation outputs are saved under that project's `artifacts/` directory.

## Browser inference demo
After training at least one project:
```bash
python demo.py
```
The Gradio demo lets a visitor select a project and upload an image. It loads the corresponding saved model. A model must exist at `project_name/artifacts/model.keras` for that project to appear as available.

## Evaluation and reporting
For each project, record the measured test accuracy, macro precision, macro recall, and confusion matrix in that project's README. For imbalanced medical data, discuss class-wise recall and precision rather than relying on accuracy alone. Do not compare scores across datasets as if they were directly equivalent.

## Repository checklist
- [x] One top-level README describing the projects and how to run them
- [x] Separate project folders and organized Python files
- [x] `requirements.txt`
- [x] `.gitignore` excludes datasets, checkpoints, and generated files
- [x] MIT `LICENSE`
- [ ] Add dataset sources and license details
- [ ] Train each model and record real evaluation metrics
- [ ] Add screenshots or a short demo GIF
- [ ] Test setup commands from a clean clone before publishing
- [ ] Push the repository to GitHub

## What I learned
Working on these projects helped me understand how convolutional neural networks and transfer learning can be applied to different image-classification tasks. I also learned that careful preprocessing and evaluation—especially checking precision, recall, and class-wise errors—are essential for building more reliable computer-vision models.

## Built with
Python · TensorFlow/Keras · MobileNetV2 · OpenCV · NumPy · scikit-learn · Gradio · Git/GitHub
