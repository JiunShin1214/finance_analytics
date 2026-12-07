"""Percentile regression and monthly sampled RankNet for the MLP comparison.

Pairwise labels, sampling budget and sampling seed follow main_run XGB intent;
the RankNet optimizer is not XGBoost's LambdaRank gradient implementation.
"""

from __future__ import annotations

import time

import numpy as np

from src.team.dan.training import common as shared

from .neural import cpu_state
from .neural import fit_predict as fit_regression
from .types import Array, Config, Device, FitResult, Record, Scorer


def partner_pool(months: Array, grades: Array) -> tuple[Array, Array, Array]:
    """Eligible peers, pooled by month and anchor grade; no cross-month/tied pairs."""
    months, grades = np.asarray(months), np.asarray(grades)
    if len(months) != len(grades) or not np.isin(grades, np.arange(10)).all():
        raise ValueError("pairwise requires matching monthly decile labels 0..9")
    pool, starts, lengths = [], np.zeros(len(grades), np.int64), np.zeros(len(grades), np.int64)
    offset = 0
    for month in np.unique(months):
        ids = np.flatnonzero(months == month)
        for grade in np.unique(grades[ids]):
            anchors = ids[grades[ids] == grade]
            peers = ids[grades[ids] != grade]
            if not len(peers):
                raise ValueError(f"no comparable grades in fitting month {month}")
            starts[anchors], lengths[anchors] = offset, len(peers)
            pool.append(peers)
            offset += len(peers)
    return np.concatenate(pool), starts, lengths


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
    fit_months: Array | None = None,
    objective: str = "percentile",
) -> FitResult:
    if objective == "percentile":
        return fit_regression(
            x, y, inner_x, out_x, params, settings, device, epochs, inner_scorer=inner_scorer
        )
    if objective != "decile" or fit_months is None:
        raise ValueError("unknown ranking objective or missing fitting months")
    return fit_pairwise(
        x, y, fit_months, inner_x, out_x, params, settings, device, epochs, inner_scorer
    )


def fit_pairwise(
    x: Array,
    y: Array,
    months: Array,
    inner_x: Array,
    out_x: Array,
    params: Record,
    settings: Config,
    device: Device,
    epochs: int,
    scorer: Scorer | None,
) -> FitResult:
    import torch
    from torch import nn

    torch.manual_seed(settings["random_state"])
    if device == "cuda":
        torch.cuda.manual_seed_all(settings["random_state"])
    torch.use_deterministic_algorithms(True)
    mean, scale = shared.train_scaler(x)

    def tensor(a):
        return torch.as_tensor(a, dtype=torch.float32, device=device)

    xt = tensor((x - mean) / scale)
    yt = tensor(y)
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
    pool, start, length = partner_pool(months, y)
    pool = torch.as_tensor(pool, dtype=torch.int64, device=device)
    start = torch.as_tensor(start, dtype=torch.int64, device=device)
    length = torch.as_tensor(length, dtype=torch.int64, device=device)
    # Keep network seed 42 and pair sampling seed 0 as distinct documented choices.
    if device == "cuda":
        torch.cuda.manual_seed_all(0)
    else:
        torch.manual_seed(0)
    batch = int(settings["batch_size"])
    pair_count = 8
    loss_sum = torch.zeros((), device=device)
    initial = [p.detach().clone() for p in model.parameters()]

    def step(first, last):
        n = last - first
        sampled = torch.rand((n, pair_count), device=device)
        offsets = start[first:last, None] + (sampled * length[first:last, None]).to(torch.int64)
        peers = pool[offsets]
        joined = torch.cat([xt[first:last], xt[peers.reshape(-1)]], dim=0)
        optimizer.zero_grad(set_to_none=True)
        scores = model(joined).flatten()
        margin = scores[:n, None] - scores[n:].reshape(n, pair_count)
        direction = torch.sign(yt[first:last, None] - yt[peers])
        pair_loss = torch.nn.functional.softplus(-direction * margin).mean()
        penalty = sum(w.square().sum() for w in weights)
        loss = pair_loss + params["alpha"] * penalty / (2 * n)
        loss.backward()
        optimizer.step()
        loss_sum.add_(loss.detach() * n)

    def reset():
        with torch.no_grad():
            for p, value in zip(model.parameters(), initial):
                p.copy_(value)
            for state in optimizer.state.values():
                for value in state.values():
                    if torch.is_tensor(value):
                        value.zero_()
            loss_sum.zero_()

    use_graph = device == "cuda" and settings.get("cuda_graph", True)
    graph = None
    if use_graph:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                step(0, min(batch, len(x)))
        torch.cuda.current_stream().wait_stream(stream)
        reset()
        torch.cuda.manual_seed_all(0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            loss_sum.zero_()
            for first in range(0, len(x), batch):
                step(first, min(first + batch, len(x)))
        reset()
        torch.cuda.synchronize()
    started = time.perf_counter()
    inner_tensor = tensor((inner_x - mean) / scale)
    curve, losses = [], []
    for epoch in range(1, epochs + 1):
        if graph is not None:
            graph.replay()
        else:
            loss_sum.zero_()
            for first in range(0, len(x), batch):
                step(first, min(first + batch, len(x)))
        loss = float(loss_sum.cpu()) / len(x)
        if not np.isfinite(loss):
            raise ValueError("nonfinite pairwise loss")
        losses.append(dict(epoch=epoch, loss=loss))
        if epoch == 1 or epoch % 50 == 0 or epoch == epochs:
            print(f"  epoch {epoch}/{epochs}, loss={loss:.6g}", flush=True)
        if epoch in (100, 200, 500) or epoch == epochs:
            with torch.no_grad():
                pred = model(inner_tensor).flatten().cpu().numpy()
            ic, n = scorer.score(pred) if scorer is not None else (None, None)
            curve.append(dict(epoch=epoch, train_loss=loss, inner_rank_ic=ic, inner_months=n))
    model.eval()
    with torch.no_grad():

        def predict(a):
            p = model(tensor((a - mean) / scale)).flatten().cpu().numpy()
            if not np.isfinite(p).all():
                raise ValueError("nonfinite pairwise prediction")
            return p

        inner, out = predict(inner_x), predict(out_x)
    expected = epochs * ((len(x) + batch - 1) // batch)
    if any(int(s["step"].item()) != expected for s in optimizer.state.values()):
        raise ValueError("pairwise optimizer update count differs")
    return (
        inner,
        out,
        dict(
            state={k: v.detach().cpu().numpy() for k, v in model.state_dict().items()},
            mean=mean,
            scale=scale,
            params=params,
            settings=settings,
            epochs=epochs,
            input_count=x.shape[1],
            curve=curve,
            losses=losses,
            adam_steps=expected,
            cuda_graph=use_graph,
            seconds=time.perf_counter() - started,
            stop_reason="fixed_epoch_budget",
            optimizer_state=cpu_state(optimizer.state_dict()),
            torch_rng_state=torch.get_rng_state(),
            cuda_rng_state=torch.cuda.get_rng_state_all() if device == "cuda" else [],
            pair_policy=(
                "8 valid different-decile peers per anchor, with replacement, each epoch; seed 0"
            ),
            pair_loss="mean softplus(-sign(label_i-label_j)*(score_i-score_j)); no NDCG weighting",
        ),
    )
