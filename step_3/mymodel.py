from pathlib import Path
import pyvista as pv
import numpy as np
import torch
from neuralop.models import FNO
import matplotlib.pyplot as plt


GRID_SIZE = 21
TRAINING_STEPS = 1000
LEARNING_RATE = 1e-3


def init_my_model() -> FNO:
    return FNO(n_modes=(12, 12), in_channels=3, out_channels=2, hidden_channels=32, n_layers=4)


def train_sim_overfit(inputs: torch.Tensor, target: torch.Tensor, steps: int = TRAINING_STEPS) -> FNO:
    torch.manual_seed(0)
    device = torch.device("cpu")

    model = init_my_model().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    for step in range(1, steps + 1):
        prediction = model(inputs[step - 1])
        loss = torch.nn.functional.mse_loss(prediction, target)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step == 1 or step % 100 == 0 or step == steps:
            print(f"Step {step}/{steps}, loss: {loss.item():.6f}")

    return model


def show_output(model: FNO, inputs: torch.Tensor, targets: torch.Tensor):
    model.eval()
    with torch.inference_mode():
        prediction = model(inputs)

    targets = targets.to(prediction.device)
    mse = torch.nn.functional.mse_loss(prediction, targets)
    mae = torch.nn.functional.l1_loss(prediction, targets)
    print(f"MSE: {mse.item():.6f}, MAE: {mae.item():.6f}")

    fig, axes = plt.subplots(2, 3, figsize=(10, 6))
    for channel, name in enumerate(("u", "v")):
        target = targets[0, channel].cpu()
        predicted = prediction[0, channel].cpu()
        error = (predicted - target).abs()

        vmin = min(target.min().item(), predicted.min().item())
        vmax = max(target.max().item(), predicted.max().item())

        axes[channel, 0].imshow(target, origin="lower", vmin=vmin, vmax=vmax)
        axes[channel, 0].set_title(f"{name}: Target")
        axes[channel, 1].imshow(predicted, origin="lower", vmin=vmin, vmax=vmax)
        axes[channel, 1].set_title(f"{name}: Vorhersage")
        axes[channel, 2].imshow(error, origin="lower", cmap="inferno")
        axes[channel, 2].set_title(f"{name}: absoluter Fehler")

    plt.tight_layout()
    output_path = Path(__file__).with_name("model_comparison.png")
    fig.savefig(output_path, dpi=150)
    print(f"Output comparison saved to {output_path}")
    plt.show()




if __name__ == "__main__":
    data = pv.read("../generated_data/physical_size_1/output_Re_500.vti")
    velocity = data.point_data["velocity"].reshape(21, 21, 3)
    u = velocity[:, :, 0]
    v = velocity[:, :, 1]
    target = np.array((u, v))
    
    #inputs = np.zeros((3, 21, 21))
    #inputs[0, -1, 1:-1] = 1
    #inputs[2, :, :] = 500

    inputs = torch.rand((1000, 1, 3, 21, 21))

    #inputs = torch.from_numpy(inputs).float().unsqueeze(0)
    target = torch.from_numpy(target).float().unsqueeze(0)

    trained_model = train_sim_overfit(inputs=inputs, target=target)

    show_output(trained_model, inputs[0], target)