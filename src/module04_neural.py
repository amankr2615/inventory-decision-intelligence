
"""Compact temporal classifiers with a shared training protocol.

Module 04: Inventory discrepancy prediction.

Features:
    - Single-thread CPU execution for OpenMP compatibility.
    - Apple MPS acceleration with CPU fallback.
    - Deterministic NumPy-based batch sampling.
    - Model-wise checkpoint recovery.
    - Incremental training diagnostics.
"""

import os

# Configure native threading before importing numerical libraries.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import gc
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch import nn
from torch.utils.data import Dataset, DataLoader, Sampler


# ============================================================
# 01. Training configuration
# ============================================================

SEED = 42
LOOKBACK = 28
MAX_HORIZON = 14

HIDDEN_DIM = 32
ATTENTION_HEADS = 4

TRAIN_SAMPLE_LIMIT = 40_000
VAL_SAMPLE_LIMIT = 12_000

TRAIN_BATCH_SIZE = 128
VAL_BATCH_SIZE = 256
TEST_BATCH_SIZE = 512

MAX_EPOCHS = 8
PATIENCE = 2
LEARNING_RATE = 0.001
GRADIENT_CLIP = 1.0

CPU_THREADS = 1

MODEL_KINDS = (
    "DLinear",
    "NLinear",
    "LSTM",
    "GRU",
    "TCN",
    "TFT_lite",
    "Patch_attention",
)


# ============================================================
# 02. Runtime configuration
# ============================================================

def configure_runtime():
    """Configure reproducible, single-thread PyTorch execution."""

    torch.set_num_threads(CPU_THREADS)

    # Inter-op threads can only be configured before parallel work.
    if torch.get_num_interop_threads() != CPU_THREADS:
        try:
            torch.set_num_interop_threads(CPU_THREADS)
        except RuntimeError as exc:
            print(
                f"[WARNING] Inter-op configuration: {exc}",
                flush=True,
            )

    torch.manual_seed(SEED)

    device = (
        "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )

    print("\n" + "=" * 65, flush=True)
    print("MODULE 04 — NEURAL BENCHMARK", flush=True)
    print("=" * 65, flush=True)
    print(f"PyTorch version : {torch.__version__}", flush=True)
    print(f"Training device : {device}", flush=True)
    print(f"CPU threads     : {torch.get_num_threads()}", flush=True)
    print(
        f"Inter-op threads: {torch.get_num_interop_threads()}",
        flush=True,
    )
    print(f"Maximum epochs  : {MAX_EPOCHS}", flush=True)
    print(f"Model count     : {len(MODEL_KINDS)}", flush=True)

    return device


# ============================================================
# 03. Deterministic NumPy sampler
# ============================================================

class NumpyRandomSampler(Sampler):
    """Generate shuffled indices without torch.randperm()."""

    def __init__(self, data_source, seed=SEED):
        self.data_source = data_source
        self.rng = np.random.default_rng(seed)

    def __iter__(self):
        # Avoid PyTorch's OpenMP-backed random permutation.
        indices = self.rng.permutation(len(self.data_source))
        return iter(indices.tolist())

    def __len__(self):
        return len(self.data_source)


# ============================================================
# 04. Lazy temporal dataset
# ============================================================

class Windows(Dataset):
    """Return historical SKU windows without materializing sequences."""

    def __init__(self, x, r, w=None):
        self.x = x
        self.r = r

        self.w = (
            np.ones(len(r[0]), dtype=np.float32)
            if w is None
            else np.asarray(w, dtype=np.float32)
        )

        if len(self.w) != len(r[0]):
            raise ValueError("Sample weights and records are misaligned.")

    def __len__(self):
        return len(self.r[0])

    def __getitem__(self, i):
        s = int(self.r[0][i])
        d = int(self.r[1][i])
        h = self.r[2][i]

        # Use only historical observations through the origin day.
        window = self.x[s, d - LOOKBACK + 1:d + 1]

        return (
            window,
            np.float32(h / MAX_HORIZON),
            np.int64(self.r[4][i]),
            self.w[i],
        )


# ============================================================
# 05. Temporal model architectures
# ============================================================

class Temporal(nn.Module):
    """Shared three-class classifier with interchangeable encoders."""

    def __init__(self, f, kind):
        super().__init__()

        self.kind = kind

        self.proj = nn.Linear(f, HIDDEN_DIM)

        # Append normalized prediction horizon to the representation.
        self.head = nn.Linear(HIDDEN_DIM + 1, 3)

        if kind in ("DLinear", "NLinear"):
            self.linear = nn.Linear(
                LOOKBACK * f,
                HIDDEN_DIM,
            )

            self.trend = nn.Linear(
                LOOKBACK * f,
                HIDDEN_DIM,
            )

        elif kind in ("LSTM", "GRU"):
            self.seq = getattr(nn, kind)(
                HIDDEN_DIM,
                HIDDEN_DIM,
                batch_first=True,
            )

        elif kind == "TCN":
            self.conv = nn.Sequential(
                nn.Conv1d(
                    HIDDEN_DIM,
                    HIDDEN_DIM,
                    kernel_size=3,
                    padding=2,
                    dilation=2,
                ),
                nn.ReLU(),
                nn.Conv1d(
                    HIDDEN_DIM,
                    HIDDEN_DIM,
                    kernel_size=3,
                    padding=4,
                    dilation=4,
                ),
                nn.ReLU(),
            )

        elif kind in ("TFT_lite", "Patch_attention"):
            self.attn = nn.MultiheadAttention(
                HIDDEN_DIM,
                ATTENTION_HEADS,
                batch_first=True,
            )

            self.norm = nn.LayerNorm(HIDDEN_DIM)

            self.pos = nn.Parameter(
                torch.zeros(1, LOOKBACK, HIDDEN_DIM)
            )

            if kind == "TFT_lite":
                self.select = nn.Linear(f, f)

                self.seq = nn.LSTM(
                    HIDDEN_DIM,
                    HIDDEN_DIM,
                    batch_first=True,
                )

                self.gate = nn.Linear(
                    HIDDEN_DIM,
                    HIDDEN_DIM,
                )

            else:
                self.patch = nn.Linear(
                    7 * f,
                    HIDDEN_DIM,
                )

        else:
            raise ValueError(f"Unsupported architecture: {kind}")

    def forward(self, x, h):
        """Encode historical observations and predict class logits."""

        k = self.kind

        # ----------------------------------------------------
        # DLinear-inspired seasonal/trend decomposition
        # ----------------------------------------------------

        if k == "DLinear":
            trend = nn.functional.avg_pool1d(
                nn.functional.pad(
                    x.transpose(1, 2),
                    (3, 3),
                    mode="replicate",
                ),
                kernel_size=7,
                stride=1,
            ).transpose(1, 2)

            seasonal = x - trend

            z = (
                self.linear(seasonal.flatten(1))
                + self.trend(trend.flatten(1))
            )

        # ----------------------------------------------------
        # NLinear-inspired last-value normalization
        # ----------------------------------------------------

        elif k == "NLinear":
            normalized = x - x[:, -1:]

            z = (
                self.linear(normalized.flatten(1))
                + self.proj(x[:, -1])
            )

        # ----------------------------------------------------
        # Recurrent temporal encoders
        # ----------------------------------------------------

        elif k in ("LSTM", "GRU"):
            sequence, _ = self.seq(self.proj(x))
            z = sequence[:, -1]

        # ----------------------------------------------------
        # Dilated temporal convolution
        # ----------------------------------------------------

        elif k == "TCN":
            projected = self.proj(x).transpose(1, 2)
            z = self.conv(projected).mean(-1)

        # ----------------------------------------------------
        # Lightweight TFT-inspired encoder
        # ----------------------------------------------------

        elif k == "TFT_lite":
            weights = self.select(x).softmax(-1)

            projected = self.proj(x * weights)

            sequence, _ = self.seq(projected)

            context, attention = self.attn(
                sequence,
                sequence,
                sequence,
            )

            gated = torch.sigmoid(
                self.gate(context)
            ) * context

            z = self.norm(sequence + gated)[:, -1]

            # Retain descriptive interpretability diagnostics.
            self.last_weights = weights.detach()
            self.last_attention = attention.detach()

        # ----------------------------------------------------
        # Patch-based attention encoder
        # ----------------------------------------------------

        else:
            patches = x.reshape(x.shape[0], 4, -1)

            projected = (
                self.patch(patches)
                + self.pos[:, :4]
            )

            context, _ = self.attn(
                projected,
                projected,
                projected,
            )

            z = self.norm(projected + context).mean(1)

        # Three mutually exclusive discrepancy classes.
        return self.head(
            torch.cat([z, h[:, None]], dim=1)
        )


# ============================================================
# 06. Training and validation utilities
# ============================================================

def train_epoch(model, loader, optimizer, device):
    """Execute one propensity-weighted training epoch."""

    model.train()

    total_loss = 0.0
    total_weight = 0.0

    for a, h, y, weight in loader:

        a = a.to(device)
        h = h.to(device)
        y = y.to(device)
        weight = weight.to(device)

        optimizer.zero_grad(set_to_none=True)

        logits = model(a, h)

        individual_loss = nn.functional.cross_entropy(
            logits,
            y,
            reduction="none",
        )

        weighted_loss = (
            individual_loss * weight
        ).sum()

        weight_sum = weight.sum().clamp_min(1e-8)

        loss = weighted_loss / weight_sum

        if not torch.isfinite(loss).item():
            raise RuntimeError("Non-finite training loss detected.")

        loss.backward()

        nn.utils.clip_grad_norm_(
            model.parameters(),
            GRADIENT_CLIP,
        )

        optimizer.step()

        total_loss += weighted_loss.detach().item()
        total_weight += weight_sum.detach().item()

    return total_loss / max(total_weight, 1e-8)


def validate_epoch(model, loader, device):
    """Calculate sample-weighted validation cross-entropy."""

    model.eval()

    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        for a, h, y, _ in loader:

            logits = model(
                a.to(device),
                h.to(device),
            )

            loss = nn.functional.cross_entropy(
                logits,
                y.to(device),
                reduction="sum",
            )

            total_loss += loss.item()
            total_samples += len(y)

    score = total_loss / max(total_samples, 1)

    if not np.isfinite(score):
        raise RuntimeError("Non-finite validation loss detected.")

    return score


# ============================================================
# 07. Checkpoint and diagnostic utilities
# ============================================================

def save_checkpoint(state, path):
    """Save model weights atomically to prevent partial checkpoints."""

    path = Path(path)
    temporary = path.with_suffix(".tmp")

    torch.save(state, temporary)

    temporary.replace(path)


def save_history(history, out):
    """Persist training diagnostics after each completed epoch."""

    path = out / "M04_neural_training.csv"
    temporary = out / "M04_neural_training.tmp"

    pd.DataFrame(history).to_csv(
        temporary,
        index=False,
    )

    temporary.replace(path)


def release_memory():
    """Release unused CPU and MPS allocations between models."""

    gc.collect()

    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


# ============================================================
# 08. Model training with early stopping
# ============================================================

def fit_model(kind, feature_count, train, val, device, history, out):
    """Train a temporal classifier and retain its best weights."""

    torch.manual_seed(SEED)

    model = Temporal(
        feature_count,
        kind,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    best = float("inf")
    state = None
    patience = 0

    for epoch in range(MAX_EPOCHS):

        epoch_start = time.perf_counter()

        print(
            f"[{kind}] Epoch {epoch + 1}/{MAX_EPOCHS} "
            f"| Device: {device} | Training...",
            flush=True,
        )

        training_loss = train_epoch(
            model,
            train,
            optimizer,
            device,
        )

        validation_loss = validate_epoch(
            model,
            val,
            device,
        )

        elapsed = time.perf_counter() - epoch_start

        history.append(
            {
                "model": kind,
                "epoch": epoch,
                "training_loss": training_loss,
                "validation_loss": validation_loss,
                "device": device,
                "execution_seconds": elapsed,
            }
        )

        save_history(history, out)

        print(
            f"[{kind}] Epoch {epoch + 1}/{MAX_EPOCHS} "
            f"| Train: {training_loss:.5f} "
            f"| Val: {validation_loss:.5f} "
            f"| Time: {elapsed:.2f}s",
            flush=True,
        )

        # Preserve the best validation checkpoint.
        if validation_loss < best:
            best = validation_loss

            state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

            patience = 0

        else:
            patience += 1

        if patience >= PATIENCE:
            print(
                f"[{kind}] Early stopping at epoch {epoch + 1}",
                flush=True,
            )
            break

    if state is None:
        raise RuntimeError(
            f"No valid checkpoint produced for {kind}."
        )

    model.load_state_dict(state)
    model.eval()

    print(
        f"[{kind}] Best validation loss: {best:.5f}",
        flush=True,
    )

    return model, state


# ============================================================
# 09. Batched inference and interpretability
# ============================================================

def predict_model(model, loader, kind, device, models):
    """Generate probabilities and descriptive attention diagnostics."""

    model.eval()

    predictions = []

    variable_sum = None
    attention_sum = None
    variable_count = 0
    attention_count = 0

    total_batches = len(loader)

    with torch.no_grad():

        for batch_index, (a, h, _, _) in enumerate(loader):

            probabilities = model(
                a.to(device),
                h.to(device),
            ).softmax(-1)

            predictions.append(
                probabilities.cpu().numpy()
            )

            # Aggregate TFT diagnostics without retaining all batches.
            if kind == "TFT_lite":

                weights = model.last_weights
                attention = model.last_attention

                batch_weights = (
                    weights.sum((0, 1)).cpu().numpy()
                )

                batch_attention = (
                    attention.sum(0).cpu().numpy()
                )

                if variable_sum is None:
                    variable_sum = batch_weights.copy()
                    attention_sum = batch_attention.copy()

                else:
                    variable_sum += batch_weights
                    attention_sum += batch_attention

                variable_count += (
                    weights.shape[0] * weights.shape[1]
                )

                attention_count += attention.shape[0]

            # Report progress during potentially large test inference.
            if (
                (batch_index + 1) % 100 == 0
                or batch_index + 1 == total_batches
            ):
                print(
                    f"[{kind}] Inference "
                    f"{batch_index + 1}/{total_batches} batches",
                    flush=True,
                )

    if not predictions:
        raise RuntimeError(f"No predictions generated for {kind}.")

    probabilities = np.concatenate(predictions)

    if not np.isfinite(probabilities).all():
        raise RuntimeError(
            f"Non-finite probabilities generated by {kind}."
        )

    if not np.allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-5,
    ):
        raise RuntimeError(
            f"Invalid probability normalization for {kind}."
        )

    if variable_count > 0 and attention_count > 0:

        np.savez(
            models / "TFT_lite_explainability.npz",
            variable_weights=(
                variable_sum / variable_count
            ),
            attention=(
                attention_sum / attention_count
            ),
        )

    return probabilities


# ============================================================
# 10. Shared neural benchmark
# ============================================================

def neural_benchmark(x, tr, va, te, w, record, models, out):
    """Train and evaluate all temporal classifiers.

    Preserves the original Module 04 function signature.

    Existing compatible neural checkpoints are reused when present.
    Test predictions are regenerated for consistent evaluation.
    """

    benchmark_start = time.perf_counter()

    models = Path(models)
    out = Path(out)

    models.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    preferred_device = configure_runtime()

    # --------------------------------------------------------
    # Validate input dimensions
    # --------------------------------------------------------

    if x.ndim != 3:
        raise ValueError(
            "Expected feature tensor: [SKU, day, feature]."
        )

    for name, records in (
        ("Training", tr),
        ("Validation", va),
        ("Test", te),
    ):
        if len(records[0]) == 0:
            raise ValueError(f"{name} records are empty.")

        if np.min(records[1]) < LOOKBACK - 1:
            raise ValueError(
                f"{name} contains insufficient historical windows."
            )

        if np.max(records[1]) >= x.shape[1]:
            raise ValueError(
                f"{name} contains invalid origin indices."
            )

    # --------------------------------------------------------
    # Normalize using training history only
    # --------------------------------------------------------

    print(
        "\n[DATA] Normalizing historical features...",
        flush=True,
    )

    mu = x[:, 90:510].mean((0, 1))
    sd = x[:, 90:510].std((0, 1))

    x = np.clip(
        (x - mu) / np.maximum(sd, 1e-4),
        -20,
        20,
    ).astype(np.float32)

    if not np.isfinite(x).all():
        raise ValueError(
            "Non-finite normalized features detected."
        )

    np.savez(
        models / "neural_scaler.npz",
        mean=mu,
        std=sd,
    )

    # --------------------------------------------------------
    # Deterministic training and validation subsets
    # --------------------------------------------------------

    rng = np.random.default_rng(SEED)

    idx = rng.choice(
        len(tr[0]),
        min(TRAIN_SAMPLE_LIMIT, len(tr[0])),
        replace=False,
    )

    v = rng.choice(
        len(va[0]),
        min(VAL_SAMPLE_LIMIT, len(va[0])),
        replace=False,
    )

    train_dataset = Windows(
        x,
        tuple(a[idx] for a in tr),
        np.asarray(w)[idx],
    )

    val_dataset = Windows(
        x,
        tuple(a[v] for a in va),
    )

    test_dataset = Windows(x, te)

    # NumPy sampler replaces shuffle=True and torch.randperm().
    train = DataLoader(
        train_dataset,
        batch_size=TRAIN_BATCH_SIZE,
        sampler=NumpyRandomSampler(train_dataset),
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    val = DataLoader(
        val_dataset,
        batch_size=VAL_BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    test = DataLoader(
        test_dataset,
        batch_size=TEST_BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    print(f"[DATA] Training samples   : {len(train_dataset):,}", flush=True)
    print(f"[DATA] Validation samples : {len(val_dataset):,}", flush=True)
    print(f"[DATA] Test samples       : {len(test_dataset):,}", flush=True)
    print(f"[DATA] Feature count      : {x.shape[-1]}", flush=True)
    print(f"[DATA] Lookback window     : {LOOKBACK}", flush=True)
    print(f"[DATA] Training batches   : {len(train):,}", flush=True)

    # --------------------------------------------------------
    # Restore previous training diagnostics
    # --------------------------------------------------------

    history_path = out / "M04_neural_training.csv"

    if history_path.exists():
        history = pd.read_csv(history_path).to_dict("records")
    else:
        history = []

    # --------------------------------------------------------
    # Sequential model benchmark
    # --------------------------------------------------------

    for model_index, kind in enumerate(MODEL_KINDS, start=1):

        model_start = time.perf_counter()

        checkpoint = models / f"{kind}.pt"

        print("\n" + "-" * 65, flush=True)
        print(
            f"MODEL {model_index}/{len(MODEL_KINDS)}: {kind}",
            flush=True,
        )
        print("-" * 65, flush=True)

        device = preferred_device

        # Reset the sampler for comparable model training order.
        train.sampler.rng = np.random.default_rng(SEED)

        # Retry on CPU only when the MPS execution fails.
        for attempt in range(2):

            model = None
            state = None

            try:

                # --------------------------------------------
                # Recover an existing neural checkpoint
                # --------------------------------------------

                if checkpoint.exists():

                    print(
                        f"[{kind}] Loading existing checkpoint...",
                        flush=True,
                    )

                    state = torch.load(
                        checkpoint,
                        map_location="cpu",
                        weights_only=True,
                    )

                    model = Temporal(
                        x.shape[-1],
                        kind,
                    )

                    model.load_state_dict(state)
                    model = model.to(device)

                    print(
                        f"[{kind}] Checkpoint restored.",
                        flush=True,
                    )

                # --------------------------------------------
                # Train a new model
                # --------------------------------------------

                else:

                    model, state = fit_model(
                        kind,
                        x.shape[-1],
                        train,
                        val,
                        device,
                        history,
                        out,
                    )

                    # Save before test inference for recovery.
                    save_checkpoint(
                        state,
                        checkpoint,
                    )

                    print(
                        f"[{kind}] Checkpoint saved.",
                        flush=True,
                    )

                # --------------------------------------------
                # Generate test probabilities
                # --------------------------------------------

                print(
                    f"[{kind}] Starting test inference...",
                    flush=True,
                )

                probabilities = predict_model(
                    model,
                    test,
                    kind,
                    device,
                    models,
                )

                if len(probabilities) != len(test_dataset):
                    raise ValueError(
                        f"Prediction count mismatch for {kind}."
                    )

                record(kind, probabilities)

                elapsed = time.perf_counter() - model_start

                print(
                    f"[{kind}] COMPLETED "
                    f"| Device: {device} "
                    f"| Time: {elapsed:.2f}s",
                    flush=True,
                )

                del probabilities
                del model
                del state

                release_memory()

                break

            except (RuntimeError, NotImplementedError) as exc:

                print(
                    f"[{kind}] Execution failure on {device}: {exc}",
                    flush=True,
                )

                if device == "cpu":
                    raise

                print(
                    f"[{kind}] Retrying with CPU fallback.",
                    flush=True,
                )

                del model
                del state

                release_memory()

                train.sampler.rng = np.random.default_rng(SEED)

                device = "cpu"

    # --------------------------------------------------------
    # Final benchmark diagnostics
    # --------------------------------------------------------

    if history:
        save_history(history, out)

    elapsed = time.perf_counter() - benchmark_start

    print("\n" + "=" * 65, flush=True)
    print("MODULE 04 — NEURAL BENCHMARK COMPLETE", flush=True)
    print(f"Architectures : {len(MODEL_KINDS)}", flush=True)
    print(f"Total runtime : {elapsed:.2f}s", flush=True)
    print(f"Runtime       : {elapsed / 60:.2f} minutes", flush=True)
    print("=" * 65, flush=True)
