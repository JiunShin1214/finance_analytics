"""Fixed-epoch PyTorch regression backend and CUDA epoch capture."""

from __future__ import annotations

import time
from types import ModuleType
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import torch as torch_types

from .common import train_scaler
from .types import Array, Config, Device, FitResult, Record, Scorer


def cpu_state(value: Any) -> Any:
    """Keep optimizer tensors portable when downloading CUDA checkpoints."""
    if isinstance(value, dict):
        return {key: cpu_state(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_state(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_state(item) for item in value)
    return value.detach().cpu() if hasattr(value, "detach") else value


def capture_epoch(
    torch: ModuleType,
    model: torch_types.nn.Module,
    optimizer: torch_types.optim.Optimizer,
    x: torch_types.Tensor,
    y: torch_types.Tensor,
    weights: list[torch_types.Tensor],
    batch: int,
    alpha: float,
    loss_sum: torch_types.Tensor,
) -> torch_types.cuda.CUDAGraph:
    """Replay the SAME chronological epoch, including its short last batch.

    Fixed inputs/shuffle=False make the epoch static. Warmup/capture updates
    are reset in-place before real training, including Adam's step counters.
    No batches are removed, padded, shuffled or combined.
    """
    initial = [p.detach().clone() for p in model.parameters()]

    def step(xb, yb):
        optimizer.zero_grad(set_to_none=True)
        mse = (model(xb) - yb).square().mean()
        penalty = sum(w.square().sum() for w in weights)
        loss = 0.5 * mse + alpha * penalty / (2 * len(xb))
        loss.backward()
        optimizer.step()
        loss_sum.add_(loss.detach() * len(xb))

    def reset():
        with torch.no_grad():
            for param, value in zip(model.parameters(), initial):
                param.copy_(value)
            for state in optimizer.state.values():
                for value in state.values():
                    if torch.is_tensor(value):
                        value.zero_()
            loss_sum.zero_()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            step(x[:batch], y[:batch])
    torch.cuda.current_stream().wait_stream(stream)
    reset()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        loss_sum.zero_()
        for first in range(0, len(x), batch):
            step(x[first : first + batch], y[first : first + batch])
    reset()
    torch.cuda.synchronize()
    return graph


def fit_predict(
    x: Array,
    y: Array,
    inner_x: Array,
    out_x: Array,
    params: Record,
    settings: Config,
    device: Device,
    epochs: int,
    *,
    inner_scorer: Scorer | None = None,
) -> FitResult:
    """Fixed epochs; record inner-validation curves without choosing an epoch.

    Objective per minibatch: 0.5*MSE + alpha*sum(weight**2)/(2*batch_n).
    Adam has no additional weight decay. Raw numeric inputs are standardized
    from fitting rows only, after shared missing-value handling.
    """
    import torch
    from torch import nn

    torch.manual_seed(settings["random_state"])
    if device == "cuda":
        torch.cuda.manual_seed_all(settings["random_state"])
    torch.use_deterministic_algorithms(True)
    mean, scale = train_scaler(x)

    def tensor(a):
        return torch.as_tensor(a, dtype=torch.float32, device=device)

    x_t, y_t = tensor((x - mean) / scale), tensor(y[:, None])
    layers = []
    width = x.shape[1]
    for hidden in params["hidden"]:
        layers.extend([nn.Linear(width, hidden), nn.ReLU()])
        width = hidden
    layers.append(nn.Linear(width, 1))
    model = nn.Sequential(*layers).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=settings["learning_rate_init"],
        **({"fused": True, "capturable": True} if device == "cuda" else {}),
    )
    weights = [p for n, p in model.named_parameters() if n.endswith("weight")]
    batch = settings["batch_size"]
    started = time.perf_counter()
    losses = []
    inner_tensor = tensor((inner_x - mean) / scale)
    curve = []
    loss_sum = torch.zeros((), device=device)
    use_graph = device == "cuda" and settings.get("cuda_graph", True)
    graph = (
        capture_epoch(torch, model, optimizer, x_t, y_t, weights, batch, params["alpha"], loss_sum)
        if use_graph
        else None
    )
    for epoch in range(epochs):
        if graph is not None:
            graph.replay()
        else:
            loss_sum.zero_()
            for first in range(0, len(x), batch):
                xb, yb = x_t[first : first + batch], y_t[first : first + batch]
                optimizer.zero_grad(set_to_none=True)
                mse = (model(xb) - yb).square().mean()
                penalty = sum(w.square().sum() for w in weights)
                loss = 0.5 * mse + params["alpha"] * penalty / (2 * len(xb))
                loss.backward()
                optimizer.step()
                loss_sum.add_(loss.detach() * len(xb))
        value = float(loss_sum.cpu()) / len(x)
        if not np.isfinite(value):
            raise ValueError("nonfinite MLP loss")
        losses.append({"epoch": epoch + 1, "loss": value})
        if epoch == 0 or (epoch + 1) % 50 == 0 or epoch + 1 == epochs:
            print(f"  epoch {epoch + 1}/{epochs}, loss={value:.6g}", flush=True)
        if epoch + 1 in (100, 200, 500) or epoch + 1 == epochs:
            with torch.no_grad():
                score = model(inner_tensor).flatten().cpu().numpy()
            metric, months = inner_scorer.score(score) if inner_scorer is not None else (None, None)
            curve.append(
                dict(epoch=epoch + 1, train_loss=value, inner_rank_ic=metric, inner_months=months)
            )
    model.eval()
    with torch.no_grad():

        def predict(a):
            result = model(tensor((a - mean) / scale)).flatten().cpu().numpy()
            if not np.isfinite(result).all():
                raise ValueError("nonfinite MLP prediction")
            return result

        inner_pred, out_pred = predict(inner_x), predict(out_x)
    state = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    expected_steps = epochs * ((len(x) + batch - 1) // batch)
    if any(int(state["step"].item()) != expected_steps for state in optimizer.state.values()):
        raise ValueError("Adam update count differs from fixed-epoch plan")
    return (
        inner_pred,
        out_pred,
        {
            "state": state,
            "mean": mean,
            "scale": scale,
            "losses": losses,
            "epochs": epochs,
            "curve": curve,
            "stop_reason": "fixed_epoch_budget",
            "optimizer_state": cpu_state(optimizer.state_dict()),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if device == "cuda" else [],
            "params": params,
            "settings": settings,
            "input_count": x.shape[1],
            "cuda_graph": use_graph,
            "adam_steps": expected_steps,
            "seconds": time.perf_counter() - started,
        },
    )
