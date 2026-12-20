# Arabic OCR Character Classifier

Classifies one segmented Arabic character per image. Word reading is a future extension.

## Dataset
AHCD/Hijja or another licensed Arabic character dataset; one character per image.

Place images into `dataset/train/<class_name>/`, `dataset/validation/<class_name>/`, and `dataset/test/<class_name>/`. Keep the same class folders in all three splits. Do not commit datasets to GitHub unless their license explicitly permits redistribution.

## Run
From the repository root:
```bash
python project_14_arabic_ocr/train.py
python project_14_arabic_ocr/evaluate.py
```

The training script uses an ImageNet-pretrained MobileNetV2 backbone with a new softmax classification head. The evaluation script reports class-wise precision/recall/F1 and a confusion matrix. Add the actual results here after running the model; no results are assumed in advance.
