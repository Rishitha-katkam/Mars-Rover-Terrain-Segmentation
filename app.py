
from pathlib import Path
import numpy as np
import torch
from PIL import Image
import gradio as gr
import segmentation_models_pytorch as smp

ROOT = Path(__file__).resolve().parent

CLASSES = ["Soil", "Bedrock", "Sand", "Big Rock"]

COLORS = np.array([
    [194, 160, 110],
    [120, 105, 90],
    [230, 190, 95],
    [255, 0, 0]
], dtype=np.uint8)

device = "cuda" if torch.cuda.is_available() else "cpu"

checkpoint = ROOT / "artifacts" / "model.pt"

model = None
size = 128

if checkpoint.exists():
    ck = torch.load(checkpoint, map_location=device)
    size = ck.get("size", 128)

    model = smp.DeepLabV3Plus(
        "resnet50",
        encoder_weights=None,
        classes=4
    ).to(device)

    model.load_state_dict(ck["state_dict"])
    model.eval()


def predict(image):

    if model is None:
        raise gr.Error(
            "Model checkpoint not found. Run python -m src.train first."
        )

    original = Image.fromarray(
        np.asarray(image).astype("uint8")
    ).convert("RGB")

    resized = original.resize((size, size))

    x = np.asarray(resized).astype("float32") / 255.0

    x = (
        x - np.array([0.485, 0.456, 0.406])
    ) / np.array([0.229, 0.224, 0.225])

    tensor = torch.tensor(
        x.transpose(2, 0, 1)[None],
        dtype=torch.float32,
        device=device
    )

    with torch.no_grad():
        mask = model(tensor).argmax(1)[0].cpu().numpy()

    mask_img = Image.fromarray(
        mask.astype("uint8")
    ).resize(original.size, Image.Resampling.NEAREST)

    m = np.asarray(mask_img)

    overlay = (
        0.55 * np.asarray(original) +
        0.45 * COLORS[m]
    ).astype("uint8")

    predicted_map = COLORS[m]

    total_pixels = m.size

    summary = "PREDICTED TERRAIN CLASS ANALYSIS\n\n"

    for i, class_name in enumerate(CLASSES):

        count = int(np.sum(m == i))
        percentage = (count / total_pixels) * 100

        summary += (
            f"{class_name}: {count} pixels "
            f"({percentage:.2f}%)\n"
        )

    return (
        Image.fromarray(overlay),
        Image.fromarray(predicted_map),
        summary
    )


# WEBSITE INTERFACE

with gr.Blocks() as demo:

    gr.Markdown("# Mars Rover Terrain Segmentation")

    gr.Markdown(
        "AI-based terrain classification using DeepLabV3+ "
        "and the AI4MARS dataset."
    )

    input_image = gr.Image(
        type="numpy",
        label="Upload a Mars Rover Image"
    )

    submit_button = gr.Button(
        "Analyze Terrain",
        variant="primary"
    )

    with gr.Row():

        overlay_output = gr.Image(
            label="Terrain Overlay"
        )

        map_output = gr.Image(
            label="Predicted Terrain Segmentation Map"
        )

    summary_output = gr.Textbox(
        label="Terrain Class Analysis",
        lines=7
    )

    gr.Markdown("## Terrain Color Legend")

    gr.HTML("""
    <div style="display:flex; flex-wrap:wrap; gap:20px;
                align-items:center; padding:10px;">

        <div>
            <span style="display:inline-block;width:20px;height:20px;
            background:rgb(194,160,110);"></span>
            <b>Soil</b>
        </div>

        <div>
            <span style="display:inline-block;width:20px;height:20px;
            background:rgb(120,105,90);"></span>
            <b>Bedrock</b>
        </div>

        <div>
            <span style="display:inline-block;width:20px;height:20px;
            background:rgb(230,190,95);"></span>
            <b>Sand</b>
        </div>

        <div>
            <span style="display:inline-block;width:20px;height:20px;
            background:rgb(255,0,0);"></span>
            <b>Big Rock</b>
        </div>

    </div>
    """)

    submit_button.click(
        fn=predict,
        inputs=input_image,
        outputs=[
            overlay_output,
            map_output,
            summary_output
        ]
    )


if __name__ == "__main__":
    demo.launch()
