from pathlib import Path
import pyvista as pv
import numpy as np
import torch
from neuralop.models import FNO
import matplotlib.pyplot as plt


GRID_SIZE = 21
TRAINING_STEPS = 1000
LEARNING_RATE = 1e-3
REYNOLDS_NUMBERS = tuple(range(500, 1401, 100))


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


def show_output(
    model: FNO,
    inputs: list[torch.Tensor],
    targets: list[torch.Tensor],
    reynolds_numbers: list[int] | tuple[int, ...] = REYNOLDS_NUMBERS,
):
    if len(reynolds_numbers) != len(inputs) or len(inputs) != len(targets):
        raise ValueError("Inputs, targets, and Reynolds numbers must have equal lengths.")

    input_batch = torch.cat(inputs, dim=0)
    target_batch = torch.cat(targets, dim=0)
    model.eval()
    with torch.inference_mode():
        prediction = model(input_batch)

    target_batch = target_batch.to(prediction.device)
    mse = torch.nn.functional.mse_loss(prediction, target_batch)
    mae = torch.nn.functional.l1_loss(prediction, target_batch)
    print(f"MSE: {mse.item():.6f}, MAE: {mae.item():.6f}")

    error = prediction - target_batch
    squared_error = error.square().mean(dim=(-2, -1))
    rmse_by_simulation = squared_error.sqrt()
    mae_by_simulation = error.abs().mean(dim=(-2, -1))
    relative_l2_by_simulation = (
        torch.linalg.vector_norm(error, dim=(-2, -1))
        / torch.linalg.vector_norm(target_batch, dim=(-2, -1)).clamp_min(
            torch.finfo(target_batch.dtype).eps
        )
    )

    channel_names = ("u", "v")
    print("\nFehlerkennzahlen pro Simulation:")
    print("Re     | u RMSE     u MAE      u rel. L2 | v RMSE     v MAE      v rel. L2")
    for simulation, reynolds_number in enumerate(reynolds_numbers):
        u_rmse, v_rmse = rmse_by_simulation[simulation].tolist()
        u_mae, v_mae = mae_by_simulation[simulation].tolist()
        u_relative_l2, v_relative_l2 = relative_l2_by_simulation[simulation].tolist()
        print(
            f"{reynolds_number:4d}   | {u_rmse:9.5f} {u_mae:9.5f} "
            f"{u_relative_l2:10.2%} | {v_rmse:9.5f} {v_mae:9.5f} "
            f"{v_relative_l2:10.2%}"
        )

    fig, axes = plt.subplots(len(inputs), 6, figsize=(18, 3 * len(inputs)), squeeze=False)
    for simulation in range(len(inputs)):
        for channel, name in enumerate(channel_names):
            target = target_batch[simulation, channel].cpu()
            predicted = prediction[simulation, channel].cpu()
            error = (predicted - target).abs()
            column = channel * 3

            vmin = min(target.min().item(), predicted.min().item())
            vmax = max(target.max().item(), predicted.max().item())

            axes[simulation, column].imshow(target, origin="lower", vmin=vmin, vmax=vmax)
            axes[simulation, column + 1].imshow(
                predicted, origin="lower", vmin=vmin, vmax=vmax
            )
            axes[simulation, column + 2].imshow(
                error, origin="lower", cmap="inferno"
            )

            if simulation == 0:
                axes[simulation, column].set_title(f"{name}: Target")
                axes[simulation, column + 1].set_title(f"{name}: Vorhersage")
                axes[simulation, column + 2].set_title(f"{name}: absoluter Fehler")
        axes[simulation, 0].set_ylabel(f"Re = {reynolds_numbers[simulation]}")

    plt.tight_layout()
    output_path = Path(__file__).with_name("model_comparison.png")
    fig.savefig(output_path, dpi=150)
    print(f"Output comparison saved to {output_path}")

    reynolds_values = np.asarray(reynolds_numbers)
    metric_fig, metric_axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    metric_values = (
        (rmse_by_simulation.cpu().numpy(), "RMSE", "RMSE"),
        (mae_by_simulation.cpu().numpy(), "MAE", "MAE"),
        (
            relative_l2_by_simulation.cpu().numpy() * 100,
            "Relativer L2-Fehler",
            "Relativer L2-Fehler (%)",
        ),
    )
    for axis, (values, title, ylabel) in zip(metric_axes.flat[:3], metric_values):
        for channel, name in enumerate(channel_names):
            axis.plot(
                reynolds_values,
                values[:, channel],
                marker="o",
                label=name,
            )
        axis.set_title(title)
        axis.set_xlabel("Reynolds-Zahl")
        axis.set_ylabel(ylabel)
        axis.set_xticks(reynolds_values)
        axis.tick_params(axis="x", labelrotation=45)
        axis.grid(True, alpha=0.3)
        axis.legend(title="Geschwindigkeit")

    parity_axis = metric_axes[1, 1]
    target_values = target_batch.cpu().numpy()
    prediction_values = prediction.cpu().numpy()
    colors = ("tab:blue", "tab:orange")
    for channel, name in enumerate(channel_names):
        parity_axis.scatter(
            target_values[:, channel].ravel(),
            prediction_values[:, channel].ravel(),
            s=8,
            alpha=0.2,
            color=colors[channel],
            label=name,
        )
    plot_min = min(target_values.min(), prediction_values.min())
    plot_max = max(target_values.max(), prediction_values.max())
    parity_axis.plot((plot_min, plot_max), (plot_min, plot_max), "k--", label="Ideal")
    parity_axis.set(
        title="Vorhersage gegen Referenz",
        xlabel="Referenzgeschwindigkeit",
        ylabel="Vorhergesagte Geschwindigkeit",
        xlim=(plot_min, plot_max),
        ylim=(plot_min, plot_max),
    )
    parity_axis.set_aspect("equal", adjustable="box")
    parity_axis.grid(True, alpha=0.3)
    parity_axis.legend(title="Geschwindigkeit")

    metrics_path = Path(__file__).with_name("quantitative_analysis.png")
    metric_fig.savefig(metrics_path, dpi=180)
    print(f"Quantitative analysis saved to {metrics_path}")
    plt.show()


def get_ten_inputs(Re_min = 500, Re_max = 1500):
    inputs = []
    for i in REYNOLDS_NUMBERS:
        input = np.zeros((3, 21, 21))
        input[0, -1, 1:-1] = 1
        input[2, :, :] = (i - Re_min) / (Re_max - Re_min)
        input = torch.from_numpy(input).float().unsqueeze(0)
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
    inputs = get_ten_inputs()
    targets = get_ten_outputs()

    trained_model = train_ten_sim_overfit(inputs=inputs, targets=targets)

    show_output(trained_model, inputs, targets)