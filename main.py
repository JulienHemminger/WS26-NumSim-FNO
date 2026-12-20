from pathlib import Path
import pyvista as pv
import numpy as np
import torch
from neuralop.models import FNO
import matplotlib.pyplot as plt


GRID_SIZE = 21
TRAINING_STEPS = 1000
LEARNING_RATE = 1e-3
RE_MIN = 500
RE_MAX = 1500
REYNOLDS_NUMBERS = tuple(range(RE_MIN, RE_MAX + 1, 10))


def init_my_model() -> FNO:
    return FNO(n_modes=(12, 12), in_channels=3, out_channels=2, hidden_channels=32, n_layers=4)


def train_ten_sim_overfit(
    inputs: list[torch.Tensor], targets: list[torch.Tensor], steps: int = TRAINING_STEPS
) -> FNO:
    torch.manual_seed(0)
    device = torch.device("cpu")

    model = init_my_model().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    for step in range(1, steps + 1):
        prediction = model(inputs[(step - 1) % 10])
        target = targets[(step - 1) % 10]
        loss = torch.nn.functional.mse_loss(prediction, target)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step == 1 or step % 100 == 0 or step == steps:
            print(f"Step {step}/{steps}, loss: {loss.item():.6f}")

    return model

def get_inputs():
    inputs = []
    input_np = np.zeros((3, 21, 21))
    input_np[0, -1, 1:-1] = 1
    for Re in REYNOLDS_NUMBERS:
        input_np[2, :, :] = Re
        input = torch.from_numpy(input_np).float().unsqueeze(0)
        inputs.append(input)

    return inputs

def get_ten_outputs():
    outputs = []
    for i in REYNOLDS_NUMBERS:
        data = pv.read(f"../generated_data/physical_size_1/output_Re_{i}.vti")
        velocity = data.point_data["velocity"].reshape(21, 21, 3)
        u = velocity[:, :, 0]
        v = velocity[:, :, 1]
        output = np.array((u, v))
        output = torch.from_numpy(output).float().unsqueeze(0)
        outputs.append(output)

    return outputs

if __name__ == "__main__":
    inputs = get_inputs()
    targets = get_outputs()
    normalized_inputs, normalized_targets = normalize(inputs, targets)

    train, validate, test = split_data(normalized_inputs, normalized_targets)

    trained_model = train_sim()