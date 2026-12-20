# Egyptian Crop Leaf-Disease Classifier

Classifies crop leaf images into dataset-defined disease categories.

## Dataset
PlantVillage-style crop-leaf dataset; verify dataset license and class labels.

Place images into `dataset/train/<class_name>/`, `dataset/validation/<class_name>/`, and `dataset/test/<class_name>/`. Keep the same class folders in all three splits. Do not commit datasets to GitHub unless their license explicitly permits redistribution.

## Run
From the repository root:
```bash
python project_13_crop_leaf/train.py
python project_13_crop_leaf/evaluate.py
```

The training script uses an ImageNet-pretrained MobileNetV2 backbone with a new softmax classification head. The evaluation script reports class-wise precision/recall/F1 and a confusion matrix. Add the actual results here after running the model; no results are assumed in advance.
