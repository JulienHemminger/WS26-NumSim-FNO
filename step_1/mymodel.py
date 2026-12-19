from pathlib import Path

from PIL import Image, ImageDraw
import numpy as np
import torch
from neuralop.models import FNO


GRID_SIZE = 21
TRAINING_STEPS = 1000
LEARNING_RATE = 1e-3


def init_my_model() -> FNO:
    return FNO(n_modes=(12, 12), in_channels=3, out_channels=2, hidden_channels=32, n_layers=4)


def load_logo_target(image_path: Path, device: torch.device) -> torch.Tensor:
    with Image.open(image_path) as image:
        rgba_image = image.convert("RGBA")
        white_background = Image.new("RGBA", rgba_image.size, (255, 255, 255, 255))
        logo = Image.alpha_composite(white_background, rgba_image)
        logo = logo.convert("L").resize((GRID_SIZE, GRID_SIZE), Image.Resampling.BILINEAR)

    pixels = np.asarray(logo, dtype=np.float32).copy() / 255.0
    target = torch.from_numpy(pixels).unsqueeze(0).unsqueeze(0)
    return target.repeat(1, 2, 1, 1).to(device)


def save_model_output(model: FNO, inputs: torch.Tensor, target: torch.Tensor) -> Path:
    model.eval()
    with torch.inference_mode():
        prediction = model(inputs)[0].cpu()

    panels = (
        ("Target", target[0, 0].cpu()),
        ("Output channel 1", prediction[0]),
        ("Output channel 2", prediction[1]),
    )
    scale = 10
    panel_size = GRID_SIZE * scale
    preview = Image.new("RGB", (panel_size * len(panels), panel_size + 24), "white")
    draw = ImageDraw.Draw(preview)

    for index, (label, channel) in enumerate(panels):
        x = index * panel_size
        draw.text((x + 4, 4), label, fill="black")
        pixels = (channel.clamp(0, 1) * 255).round().byte().numpy()
        image = Image.fromarray(pixels).resize(
            (panel_size, panel_size),
            Image.Resampling.NEAREST,
        )
        preview.paste(image.convert("RGB"), (x, 24))

    output_path = Path(__file__).with_name("model_output.png")
    preview.save(output_path)
    return output_path


def train_logo_overfit(steps: int = TRAINING_STEPS) -> FNO:
    torch.manual_seed(0)
    device = torch.device("cpu")

    model = init_my_model().to(device)
    inputs = torch.randn(1, 3, GRID_SIZE, GRID_SIZE, device=device)
    target = load_logo_target(Path(__file__).with_name("sgs_logo.png"), device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    for step in range(1, steps + 1):
        prediction = model(inputs)
        loss = torch.nn.functional.mse_loss(prediction, target)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step == 1 or step % 100 == 0 or step == steps:
            print(f"Step {step}/{steps}, loss: {loss.item():.6f}")

    output_path = save_model_output(model, inputs, target)
    print(f"Output comparison saved to {output_path}")
    return model


if __name__ == "__main__":
    train_logo_overfit()
