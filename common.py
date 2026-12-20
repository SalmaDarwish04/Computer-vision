import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset"
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)

def load_splits():
    splits = {}
    for split in ("train", "validation", "test"):
        path = DATASET / split
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}. See the project README for the required folder layout.")
        ds = tf.keras.utils.image_dataset_from_directory(
            path, image_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
            label_mode="int", shuffle=(split == "train")
        )
        splits[split] = ds
    return splits

def build_model(num_classes):
    base = tf.keras.applications.MobileNetV2(
        input_shape=(*IMAGE_SIZE, 3), include_top=False, weights="imagenet"
    )
    base.trainable = False
    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3))
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model

def get_class_names():
    train = tf.keras.utils.image_dataset_from_directory(
        DATASET / "train", image_size=IMAGE_SIZE, batch_size=BATCH_SIZE
    )
    return train.class_names

def evaluate_model():
    test = tf.keras.utils.image_dataset_from_directory(
        DATASET / "test", image_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
        label_mode="int", shuffle=False
    )
    model_path = ARTIFACTS / "model.keras"
    if not model_path.exists():
        raise FileNotFoundError(f"Train the model first: {model_path} not found.")
    model = tf.keras.models.load_model(model_path)
    y_true = np.concatenate([labels.numpy() for _, labels in test])
    probabilities = model.predict(test)
    y_pred = probabilities.argmax(axis=1)
    names = get_class_names()
    report = classification_report(y_true, y_pred, target_names=names, output_dict=True, zero_division=0)
    matrix = confusion_matrix(y_true, y_pred).tolist()
    result = {"class_names": names, "classification_report": report, "confusion_matrix": matrix}
    with open(ARTIFACTS / "evaluation.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(classification_report(y_true, y_pred, target_names=names, zero_division=0))
    print("Confusion matrix:\\n", np.array(matrix))
    print(f"Saved metrics to {ARTIFACTS / 'evaluation.json'}")
