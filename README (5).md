# Medical Imaging Screening Classifier

Classifies medical images into dataset-defined categories. Educational use only; not for diagnosis.

## Dataset
Choose one licensed task dataset, such as APTOS retinopathy grading or chest X-rays.

Place images into `dataset/train/<class_name>/`, `dataset/validation/<class_name>/`, and `dataset/test/<class_name>/`. Keep the same class folders in all three splits. Do not commit datasets to GitHub unless their license explicitly permits redistribution.

## Run
From the repository root:
```bash
python project_18_medical_imaging/train.py
python project_18_medical_imaging/evaluate.py
```

The training script uses an ImageNet-pretrained MobileNetV2 backbone with a new softmax classification head. The evaluation script reports class-wise precision/recall/F1 and a confusion matrix. Add the actual results here after running the model; no results are assumed in advance.
