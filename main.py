from io import BytesIO
from dataclasses import dataclass
from itertools import product
from pathlib import Path
import sys
import time
import pyvista as pv
import numpy as np
import torch
from neuralop.models import FNO


GRID_SIZE = 21
RE_MIN = 500
RE_MAX = 1500
REYNOLDS_NUMBERS = tuple(range(RE_MIN, RE_MAX + 1, 10))
MAX_MODEL_SIZE_BYTES = 5 * 1024 * 1024


@dataclass(frozen=True)
class Hyperparameters:
    n_modes: tuple[int, int]
    hidden_channels: int
    n_layers: int
    learning_rate: float
    batch_size: int
    epochs: int
    optimizer: str
    loss_function: str


@dataclass(frozen=True)
class ModelSize:
    n_modes: tuple[int, int]
    hidden_channels: int
    n_layers: int


HYPERPARAMETER_GRID = {
    "model_size": [
        ModelSize(n_modes=(8, 8), hidden_channels=16, n_layers=2),
        ModelSize(n_modes=(12, 12), hidden_channels=32, n_layers=4),
        ModelSize(n_modes=(16, 16), hidden_channels=32, n_layers=4),
    ],
    "learning_rate": [1e-3, 5e-4, 1e-4],
    "batch_size": [4, 8, 16],
    "epochs": [100, 250, 500],
    "optimizer": ["Adam", "AdamW", "SGD"],
    "loss_function": ["MSE", "MAE", "SmoothL1"],
}

def init_my_model(hyperparameters: Hyperparameters) -> FNO:
    return FNO(
        n_modes=hyperparameters.n_modes,
        in_channels=3,
        out_channels=2,
        hidden_channels=hyperparameters.hidden_channels,
        n_layers=hyperparameters.n_layers,
    )


def train_sim(
    data: tuple[list[torch.Tensor], list[torch.Tensor]],
    hyperparameters: Hyperparameters,
) -> FNO:
    inputs, targets = data
    if len(inputs) != len(targets):
        raise ValueError("inputs and targets must contain the same number of samples")
    if not inputs:
        raise ValueError("training data must contain at least one sample")

    torch.manual_seed(0)
    device = torch.device("cpu")
    model = init_my_model(hyperparameters).to(device)

    optimizers = {
        "Adam": torch.optim.Adam,
        "AdamW": torch.optim.AdamW,
        "SGD": torch.optim.SGD,
    }
    if hyperparameters.optimizer not in optimizers:
        raise ValueError(f"Unsupported optimizer: {hyperparameters.optimizer}")
    optimizer = optimizers[hyperparameters.optimizer](
        model.parameters(), lr=hyperparameters.learning_rate
    )

    loss_functions = {
        "MSE": torch.nn.functional.mse_loss,
        "MAE": torch.nn.functional.l1_loss,
        "SmoothL1": torch.nn.functional.smooth_l1_loss,
    }
    if hyperparameters.loss_function not in loss_functions:
        raise ValueError(f"Unsupported loss function: {hyperparameters.loss_function}")
    loss_function = loss_functions[hyperparameters.loss_function]

    input_batch = torch.cat(inputs).to(device)
    target_batch = torch.cat(targets).to(device)
    model.train()
    for _ in range(hyperparameters.epochs):
        shuffled_indices = torch.randperm(len(input_batch))
        for indices in shuffled_indices.split(hyperparameters.batch_size):
            prediction = model(input_batch[indices])
            loss = loss_function(prediction, target_batch[indices])

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    return model


def get_inputs():
    inputs = []
    input_np = np.zeros((3, GRID_SIZE, GRID_SIZE))
    input_np[0, -1, 1:-1] = 1
    for Re in REYNOLDS_NUMBERS:
        input_np[2, :, :] = Re
        input = torch.from_numpy(input_np).float().unsqueeze(0)
        inputs.append(input)

    return inputs

def get_outputs():
    outputs = []
    for Re in REYNOLDS_NUMBERS:
        path = (
            Path(__file__).with_name("generated_data")
            / "physical_size_1"
            / f"output_Re_{Re}.vti"
        )
        data = pv.read(path)
        velocity = data.point_data["velocity"].reshape(GRID_SIZE, GRID_SIZE, 3)
        u = velocity[:, :, 0]
        v = velocity[:, :, 1]
        output = np.array((u, v))
        output = torch.from_numpy(output).float().unsqueeze(0)
        outputs.append(output)

    return outputs

def normalize_splits(splits):
    _, train_targets = splits[0]
    target_batch = torch.cat(train_targets, dim=0)
    min_u = target_batch[:, 0].min()
    max_u = target_batch[:, 0].max()
    min_v = target_batch[:, 1].min()
    max_v = target_batch[:, 1].max()

    min_Re = RE_MIN
    max_Re = RE_MAX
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

    normalized_splits = []
    for inputs, targets in splits:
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

        normalized_splits.append((normalized_inputs, normalized_targets))

    return tuple(normalized_splits)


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


def evaluate_mse(
    model: FNO,
    data: tuple[list[torch.Tensor], list[torch.Tensor]],
    batch_size: int,
) -> float:
    inputs, targets = data
    if len(inputs) != len(targets):
        raise ValueError("inputs and targets must contain the same number of samples")
    if not inputs:
        raise ValueError("evaluation data must contain at least one sample")

    input_batch = torch.cat(inputs)
    target_batch = torch.cat(targets)
    model.eval()
    squared_error = 0.0
    with torch.inference_mode():
        for start in range(0, len(input_batch), batch_size):
            end = start + batch_size
            prediction = model(input_batch[start:end])
            batch_loss = torch.nn.functional.mse_loss(
                prediction, target_batch[start:end]
            )
            squared_error += batch_loss.item() * len(prediction)
    return squared_error / len(input_batch)


def brute_force_search(
    train_data: tuple[list[torch.Tensor], list[torch.Tensor]],
    validation_data: tuple[list[torch.Tensor], list[torch.Tensor]],
) -> tuple[FNO, Hyperparameters, dict[str, float]]:
    grid_values = tuple(HYPERPARAMETER_GRID.values())
    if any(not values for values in grid_values):
        raise ValueError("every hyperparameter must have at least one candidate")

    best_model = None
    best_hyperparameters = None
    best_losses = None
    configurations = product(*grid_values)
    total_configurations = int(np.prod([len(values) for values in grid_values]))
    search_started = time.perf_counter()
    print_search_progress(0, total_configurations, search_started)

    for index, values in enumerate(configurations, start=1):
        model_size, learning_rate, batch_size, epochs, optimizer, loss_function = (
            values
        )
        hyperparameters = Hyperparameters(
            n_modes=model_size.n_modes,
            hidden_channels=model_size.hidden_channels,
            n_layers=model_size.n_layers,
            learning_rate=learning_rate,
            batch_size=batch_size,
            epochs=epochs,
            optimizer=optimizer,
            loss_function=loss_function,
        )
        print(f"\nSetup {index}/{total_configurations}: {hyperparameters}")
        model = train_sim(train_data, hyperparameters)
        losses = {
            "train_mse": evaluate_mse(
                model, train_data, hyperparameters.batch_size
            ),
            "validation_mse": evaluate_mse(
                model, validation_data, hyperparameters.batch_size
            ),
        }
        print(
            f"Train MSE: {losses['train_mse']:.6f}, "
            f"Validation MSE: {losses['validation_mse']:.6f}"
        )

        if best_losses is None or (
            losses["validation_mse"],
            losses["train_mse"],
        ) < (
            best_losses["validation_mse"],
            best_losses["train_mse"],
        ):
            best_model = model
            best_hyperparameters = hyperparameters
            best_losses = losses

        print_search_progress(index, total_configurations, search_started)

    if best_model is None or best_hyperparameters is None or best_losses is None:
        raise RuntimeError("Hyperparameter search produced no result")

    print(f"\nBest setup: {best_hyperparameters}")
    print(
        f"Best train MSE: {best_losses['train_mse']:.6f}, "
        f"best validation MSE: {best_losses['validation_mse']:.6f}"
    )
    return best_model, best_hyperparameters, best_losses


def format_duration(seconds: float) -> str:
    total_seconds = max(0, int(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes:02}m {seconds:02}s"
    return f"{minutes}m {seconds:02}s"


def print_search_progress(
    completed: int, total: int, started_at: float
) -> None:
    elapsed = time.perf_counter() - started_at
    eta = elapsed / completed * (total - completed) if completed else None
    width = 30
    filled = int(width * completed / total)
    bar = "#" * filled + "-" * (width - filled)
    eta_text = format_duration(eta) if eta is not None else "wird ermittelt"
    progress = (
        f"Suche [{bar}] {completed}/{total} "
        f"| vergangen {format_duration(elapsed)} | Restzeit {eta_text}"
    )
    line_ending = "\n" if completed == total or not sys.stdout.isatty() else "\r"
    print(progress, end=line_ending, flush=True)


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
    buffer = BytesIO()
    torch.save(model.state_dict(), buffer)
    model_bytes = buffer.getvalue()
    if len(model_bytes) >= MAX_MODEL_SIZE_BYTES:
        raise ValueError(
            f"Model checkpoint is {len(model_bytes) / (1024 * 1024):.2f} MiB; "
            "the maximum allowed size is below 5 MiB"
        )
    Path(__file__).with_name("model.pt").write_bytes(model_bytes)


if __name__ == "__main__":
    inputs = get_inputs()
    targets = get_outputs()
    train, validate, test = split_data(inputs, targets)
    train, validate, test = normalize_splits((train, validate, test))

    trained_model, _, _ = brute_force_search(train, validate)
    test_model(trained_model, test)
    safe_model(trained_model)