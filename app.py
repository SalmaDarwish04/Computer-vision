"""Web demo:  pip install -r requirements.txt && python -m isp_demo.app

Upload any photo; it is converted to a simulated RGGB RAW frame and pushed through the ISP.
Drag the slider to watch each stage. (Deploy for free on Hugging Face Spaces as a Gradio Space.)"""
import cv2
import gradio as gr
from isp_demo.pipeline_view import render_stage
from isp_demo.sample import sample_image
from isp_demo.isp import STAGE_NAMES


def run(image, stage):
    if image is None:
        bgr = sample_image()
    else:
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    out, caption = render_stage(bgr, stage)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB), caption


with gr.Blocks(title="Build-Your-Own ISP") as demo:
    gr.Markdown("# Build-Your-Own ISP\nStep a simulated RAW sensor frame through black-level, "
                "demosaic, white balance and gamma. Leave the image empty to use the bundled sample.")
    with gr.Row():
        inp = gr.Image(type="numpy", label="Photo (optional)")
        out = gr.Image(label="ISP output")
    stage = gr.Slider(0, len(STAGE_NAMES) - 1, value=4, step=1, label="Pipeline stage (0 = RAW ... 4 = final)")
    cap = gr.Textbox(label="Stage", interactive=False)
    for ctrl in (inp, stage):
        ctrl.change(run, [inp, stage], [out, cap])
    demo.load(run, [inp, stage], [out, cap])

if __name__ == "__main__":
    demo.launch()
