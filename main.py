from pathlib import Path
import pyvista as pv
import numpy as np
import torch
from neuralop.models import FNO
import matplotlib.pyplot as plt


GRID_SIZE = 21
LEARNING_RATE = 1e-3
RE_MIN = 500
RE_MAX = 1500
REYNOLDS_NUMBERS = tuple(range(RE_MIN, RE_MAX + 1, 10))


def init_my_model() -> FNO:
    return FNO(n_modes=(12, 12), in_channels=3, out_channels=2, hidden_channels=32, n_layers=4)


def train_sim(data: tuple[list[torch.Tensor], list[torch.Tensor]]) -> FNO:
    inputs, targets = data
    if len(inputs) != len(targets):
        raise ValueError("inputs and targets must contain the same number of samples")
    if not inputs:
        raise ValueError("training data must contain at least one sample")

    torch.manual_seed(0)
    device = torch.device("cpu")

    model = init_my_model().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    total_steps = len(inputs)

    for step, (input_tensor, target) in enumerate(zip(inputs, targets), start=1):
        prediction = model(input_tensor.to(device))
        loss = torch.nn.functional.mse_loss(prediction, target.to(device))

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step == 1 or step % 10 == 0 or step == total_steps:
            print(f"Step {step}/{total_steps}, loss: {loss.item():.6f}")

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

def get_outputs():
    outputs = []
    for Re in REYNOLDS_NUMBERS:
        data = pv.read(f"./generated_data/physical_size_1/output_Re_{Re}.vti")
        velocity = data.point_data["velocity"].reshape(21, 21, 3)
        u = velocity[:, :, 0]
        v = velocity[:, :, 1]
        output = np.array((u, v))
        output = torch.from_numpy(output).float().unsqueeze(0)
        outputs.append(output)

    return outputs

def normalize(inputs: list[torch.Tensor], targets: list[torch.Tensor]):
    min_Re = REYNOLDS_NUMBERS[0]
    max_Re = REYNOLDS_NUMBERS[-1]

    target_batch = torch.cat(targets, dim=0)
    min_u = target_batch[:, 0].min()
    max_u = target_batch[:, 0].max()
    min_v = target_batch[:, 1].min()
    max_v = target_batch[:, 1].max()

    min_max = {
        "inputs": {
            "re": {
                "max": float(max_Re),
                "min": float(min_Re),
            }
        },
        "labels": {
            "u": {
                "max": float(max_u.item()),
                "min": float(min_u.item()),
            },
            "v": {
                "max": float(max_v.item()),
                "min": float(min_v.item()),
            },
        },
    }

    yaml_path = Path(__file__).with_name("min_max.yaml")
    yaml_path.write_text(
        "inputs:\n"
        "  re:\n"
        f"    max: {min_max['inputs']['re']['max']}\n"
        f"    min: {min_max['inputs']['re']['min']}\n"
        "labels:\n"
        "  u:\n"
        f"    max: {min_max['labels']['u']['max']}\n"
        f"    min: {min_max['labels']['u']['min']}\n"
        "  v:\n"
        f"    max: {min_max['labels']['v']['max']}\n"
        f"    min: {min_max['labels']['v']['min']}\n",
        encoding="utf-8",
    )

    normalized_inputs = []
    for input_tensor in inputs:
        normalized_input = input_tensor.clone()
        normalized_input[:, 2, :, :] = (
            normalized_input[:, 2, :, :] - min_Re
        ) / (max_Re - min_Re)
        normalized_inputs.append(normalized_input)

    normalized_targets = []
    for target in targets:
        normalized_target = target.clone()
        normalized_target[:, 0, :, :] = (
            normalized_target[:, 0, :, :] - min_u
        ) / (max_u - min_u)
        normalized_target[:, 1, :, :] = (
            normalized_target[:, 1, :, :] - min_v
        ) / (max_v - min_v)
        normalized_targets.append(normalized_target)

    return normalized_inputs, normalized_targets


def split_data(
    inputs: list[torch.Tensor],
    targets: list[torch.Tensor],
    train_ratio: float = 0.8,
    validation_ratio: float = 0.1,
    test_ratio: float = 0.1,
):
    if len(inputs) != len(targets):
        raise ValueError("inputs and targets must contain the same number of samples")

    ratios = (train_ratio, validation_ratio, test_ratio)
    if any(not np.isfinite(ratio) or ratio < 0 for ratio in ratios):
        raise ValueError("split ratios must be finite and non-negative")
    if not np.isclose(sum(ratios), 1.0):
        raise ValueError("split ratios must sum to 1")

    indices = np.random.default_rng(0).permutation(len(inputs))
    train_end = int(train_ratio * len(inputs))
    validation_end = int((train_ratio + validation_ratio) * len(inputs))

    splits = []
    for split_indices in (
        indices[:train_end],
        indices[train_end:validation_end],
        indices[validation_end:],
    ):
        splits.append(
            (
                [inputs[index] for index in split_indices],
                [targets[index] for index in split_indices],
            )
        )

    return tuple(splits)


def validate_model(model, validation_data):
    inputs, targets = validation_data
    model.eval()

    losses = []

    with torch.no_grad():
        for input_tensor, target in zip(inputs, targets):
            prediction = model(input_tensor)
            loss = torch.nn.functional.mse_loss(prediction, target)
            losses.append(loss.item())

    mean_loss = sum(losses) / len(losses)
    print(f"Validation loss: {mean_loss:.6f}")

def test_model(model, test_data):
    inputs, targets = test_data
    if len(inputs) != len(targets):
        raise ValueError("inputs and targets must contain the same number of samples")
    if not inputs:
        raise ValueError("test data must contain at least one sample")

    model.eval()
    predictions = []

    with torch.inference_mode():
        for input_tensor in inputs:
            predictions.append(model(input_tensor))

    prediction = torch.cat(predictions, dim=0)
    target = torch.cat(targets, dim=0).to(prediction.device)

    mse = torch.nn.functional.mse_loss(prediction, target)
    mae = torch.nn.functional.l1_loss(prediction, target)

    error = prediction - target
    rmse_per_sample = error.square().mean(dim=(-2, -1)).sqrt()
    mae_per_sample = error.abs().mean(dim=(-2, -1))
    relative_l2_per_sample = (
        torch.linalg.vector_norm(error, dim=(-2, -1))
        / torch.linalg.vector_norm(target, dim=(-2, -1)).clamp_min(
            torch.finfo(target.dtype).eps
        )
    )

    print(f"Test MSE: {mse.item():.6f}")
    print(f"Test MAE: {mae.item():.6f}")
    print("\nFehlerkennzahlen pro Test-Sample:")
    print("Sample | u RMSE   u MAE    u rel. L2 | v RMSE   v MAE    v rel. L2")
    for sample, (u_rmse, v_rmse) in enumerate(rmse_per_sample):
        u_mae, v_mae = mae_per_sample[sample]
        u_relative_l2, v_relative_l2 = relative_l2_per_sample[sample]
        print(
            f"{sample + 1:6d} | "
            f"{u_rmse.item():.6f} {u_mae.item():.6f} {u_relative_l2.item():.2%} | "
            f"{v_rmse.item():.6f} {v_mae.item():.6f} {v_relative_l2.item():.2%}"
        )

def safe_model(model):
    torch.save(model.state_dict(), "model.pt")


if __name__ == "__main__":
    inputs = get_inputs()
    targets = get_outputs()
    normalized_inputs, normalized_targets = normalize(inputs, targets)

    train, validate, test = split_data(normalized_inputs, normalized_targets)

    trained_model = train_sim(train)

    validate_model(trained_model, validate)

    test_model(trained_model, test)

    safe_model(trained_model)