from pathlib import Path
import gradio as gr
import numpy as np
import tensorflow as tf
from PIL import Image

ROOT = Path(__file__).resolve().parent
PROJECTS = {
    "Crop leaf disease": "project_13_crop_leaf",
    "Arabic character": "project_14_arabic_ocr",
    "Medical imaging": "project_18_medical_imaging",
}

def predict(project_label, image):
    folder = PROJECTS[project_label]
    model_path = ROOT / folder / "artifacts" / "model.keras"
    if not model_path.exists():
        raise gr.Error(f"No trained model found for {project_label}. Train that project first.")
    model = tf.keras.models.load_model(model_path)
    image = image.convert("RGB").resize((224, 224))
    array = np.asarray(image, dtype=np.float32)[None, ...]
    array = tf.keras.applications.mobilenet_v2.preprocess_input(array)
    probabilities = model.predict(array, verbose=0)[0]
    train_dir = ROOT / folder / "dataset" / "train"
    class_names = sorted(p.name for p in train_dir.iterdir() if p.is_dir())
    return {class_names[i]: float(probabilities[i]) for i in range(len(class_names))}

with gr.Blocks() as app:
    gr.Markdown("# Deep Vision — Image Classification Demo")
    gr.Markdown("Educational demonstration only. Medical predictions are not clinical advice.")
    project = gr.Dropdown(list(PROJECTS), value="Crop leaf disease", label="Select project")
    image = gr.Image(type="pil", label="Upload an image")
    output = gr.Label(num_top_classes=5, label="Prediction scores")
    gr.Button("Classify").click(predict, inputs=[project, image], outputs=output)

if __name__ == "__main__":
    app.launch()
