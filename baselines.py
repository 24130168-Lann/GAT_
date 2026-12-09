"""
So sánh GAT với RF, RF-bal, MLP, GCN và GCN-match trên nhiều seed (42..46).

Giao thức:
- Train: timestep 1-29
- Validation: timestep 30-34
- Test: timestep 35-49
- Neural models: weighted NLLLoss, Adam, ReduceLROnPlateau,
  chọn checkpoint theo Validation Average Precision, early stopping.
- Threshold: tối ưu F1 trên Validation; nếu hòa F1, ưu tiên Precision cao hơn.
- Test chỉ dùng để báo cáo, không dùng chọn checkpoint hoặc threshold.

"""
import argparse
import gc
import hashlib
import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import scipy
import sklearn
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch_geometric.nn import GCNConv

from model import EllipticGAT



# 1. COMMAND-LINE ARGUMENTS
parser = argparse.ArgumentParser(
    description="Compare RF, RF-balanced, MLP, GCN, GCN-match and GAT on Elliptic."
)
parser.add_argument("--seeds", type=int, default=5)
parser.add_argument("--seed0", type=int, default=42)
parser.add_argument("--epochs", type=int, default=400)
parser.add_argument("--patience", type=int, default=50)
args = parser.parse_args()

if args.seeds < 2:
    parser.error("--seeds phải >= 2 để tính sample SD và KTC 95%.")
if args.seed0 < 0:
    parser.error("--seed0 phải là số nguyên không âm.")
if args.epochs < 1:
    parser.error("--epochs phải >= 1.")
if args.patience < 1:
    parser.error("--patience phải >= 1.")

SEEDS = list(range(args.seed0, args.seed0 + args.seeds))

# 2. CONFIGURATION
TRAIN_CFG = {
    "lr": 0.005,
    "weight_decay": 1e-4,
    "max_epochs": args.epochs,
    "early_stopping_patience": args.patience,
    "min_delta": 1e-4,
    "selection_metric": "validation_average_precision",
    "threshold_metric": "validation_f1",
    "scheduler": {
        "name": "ReduceLROnPlateau",
        "mode": "max",
        "factor": 0.5,
        "patience": 15,
        "threshold": 1e-4,
        "threshold_mode": "abs",
        "min_lr": 1e-5,
    },
}

RF_CFG = {"n_estimators": 300}
MLP_CFG = {"in_ch": 165, "hidden": 128, "dropout": 0.3}
GCN_CFG = {"in_ch": 165, "hidden": 128, "out_ch": 2, "dropout": 0.3}


def set_seed(seed: int) -> None:
    """Thiết lập seed nhất quán với train.ipynb."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False



# 3. LOAD DATA AND VALIDATE THE SPLIT
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_PATH = Path("saved_models/data.pt")

if not DATA_PATH.is_file():
    raise FileNotFoundError(f"Không tìm thấy dữ liệu: {DATA_PATH.resolve()}")

data = torch.load(DATA_PATH, map_location="cpu", weights_only=True)

required_keys = {
    "x", "edge_index", "y", "timestep",
    "train_mask", "val_mask", "test_mask",
}
missing_keys = required_keys - set(data.keys())
if missing_keys:
    raise ValueError(f"data.pt thiếu các trường: {sorted(missing_keys)}")

x = data["x"]
ei = data["edge_index"]
y = data["y"]
t = data["timestep"]
tr = data["train_mask"]
va = data["val_mask"]
te = data["test_mask"]

if x.ndim != 2 or x.dtype != torch.float32:
    raise TypeError("x phải là tensor 2 chiều, dtype=torch.float32.")
if ei.ndim != 2 or ei.shape[0] != 2 or ei.dtype != torch.long:
    raise TypeError("edge_index phải có shape [2, E], dtype=torch.long.")
if y.dtype != torch.long or t.dtype != torch.long:
    raise TypeError("y và timestep phải có dtype=torch.long.")

num_nodes = int(x.shape[0])
num_features = int(x.shape[1])
num_edges = int(ei.shape[1])
for name, tensor in {
    "y": y,
    "timestep": t,
    "train_mask": tr,
    "val_mask": va,
    "test_mask": te,
}.items():
    if tensor.ndim != 1 or tensor.numel() != num_nodes:
        raise ValueError(f"{name} không có số phần tử tương ứng với số node.")

for name, mask in {"train": tr, "validation": va, "test": te}.items():
    if mask.dtype != torch.bool:
        raise TypeError(f"{name}_mask phải có dtype=torch.bool.")

if not torch.isfinite(x).all():
    raise ValueError("Features chứa NaN hoặc Inf.")

if set(y.unique().tolist()) != {-1, 0, 1}:
    raise ValueError("Nhãn phải gồm đúng -1 (unknown), 0 (licit), 1 (illicit).")

labeled_mask = y >= 0

# Kiểm tra chính xác temporal split
expected_masks = {
    "train": labeled_mask & (t >= 1) & (t <= 29),
    "validation": labeled_mask & (t >= 30) & (t <= 34),
    "test": labeled_mask & (t >= 35) & (t <= 49),
}

actual_masks = {
    "train": tr,
    "validation": va,
    "test": te,
}

for split_name, expected_mask in expected_masks.items():
    if not torch.equal(actual_masks[split_name], expected_mask):
        raise ValueError(
            f"{split_name} mask không khớp với temporal split quy định."
        )

print("Temporal split validation: PASSED")
if not torch.equal(tr | va | te, labeled_mask):
    raise ValueError("Train/validation/test masks không bao phủ chính xác toàn bộ node có nhãn.")
if (tr & va).any() or (tr & te).any() or (va & te).any():
    raise ValueError("Các split bị chồng lấn.")
if (y[tr] < 0).any() or (y[va] < 0).any() or (y[te] < 0).any():
    raise ValueError("Unknown nodes không được nằm trong các mask giám sát.")

if ei.numel() > 0:
    if int(ei.min()) < 0 or int(ei.max()) >= num_nodes:
        raise ValueError("edge_index chứa node index ngoài phạm vi.")

# Xác nhận mọi cạnh vẫn nằm trong cùng timestep.
if not torch.equal(t[ei[0]], t[ei[1]]):
    raise ValueError("Phát hiện cạnh nối hai timestep khác nhau.")

WINDOWS = [
    ("test_35_49", te),
    ("test_35_42", te & (t <= 42)),
    ("test_43_49", te & (t >= 43)),
]

# Mỗi split dùng để đánh giá phải có đủ hai lớp.
for split_name, mask in [("train", tr), ("validation", va)] + WINDOWS:
    labels = set(y[mask].unique().tolist())
    if labels != {0, 1}:
        raise ValueError(f"Tập {split_name} không có đủ cả hai lớp 0 và 1: {labels}")

# Dữ liệu đưa lên GPU cho neural models.
x_d = x.to(device)
ei_d = ei.to(device)
y_d = y.to(device)
tr_d = tr.to(device)

# Dữ liệu NumPy dùng cho sklearn.
y_val = y[va].numpy()
tr_np = tr.numpy()
va_np = va.numpy()

GAT_CFG = {
    "in_ch": num_features,
    "hidden": 64,
    "heads": 8,
    "out_ch": 2,
    "dropout": 0.4,
}

if num_features != MLP_CFG["in_ch"] or num_features != GCN_CFG["in_ch"]:
    raise ValueError(
        f"Số features thực tế ({num_features}) không khớp cấu hình MLP/GCN."
    )


# 4. MODEL DEFINITIONS
class MLP(nn.Module):
    """Baseline không dùng đồ thị: chỉ sử dụng features của node."""

    def __init__(self, in_ch=165, hidden=128, dropout=0.3):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(in_ch, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden // 2, 2),
        )

    def forward(self, x, edge_index):
        return F.log_softmax(self.net(x), dim=1)


class GCN(nn.Module):
    """Baseline graph convolution không sử dụng attention."""

    def __init__(self, in_ch=165, hidden=128, out_ch=2, dropout=0.3):
        super().__init__()

        self.dropout = dropout

        self.c1 = GCNConv(in_ch, hidden)
        self.c2 = GCNConv(hidden, hidden)
        self.c3 = GCNConv(hidden, out_ch)

    def forward(self, x, edge_index):
        x = F.dropout(
            x, p=self.dropout, training=self.training
        )

        x = F.relu(self.c1(x, edge_index))

        x = F.dropout(
            x, p=self.dropout, training=self.training
        )

        x = F.relu(self.c2(x, edge_index))

        x = F.dropout(
            x, p=self.dropout, training=self.training
        )

        return F.log_softmax(
            self.c3(x, edge_index), dim=1
        )



# 5. GRAPH STATISTICS AND PARAMETER-MATCHED GCN
# Kiểm tra self-loop trong Edgelist gốc
n_self_loops = int((ei[0] == ei[1]).sum())

if n_self_loops != 0:
    raise ValueError(
        "Dữ liệu đã có self-loop; "
        "GCNConv/GATConv sẽ xử lý self-loop mặc định."
    )


# Tính in-degree của các node
indegree = torch.bincount(
    ei[1],
    minlength=num_nodes
)

test_timestep_mask = (
    (t >= 35) & (t <= 49)
)


# Thống kê cấu trúc đồ thị
graph_stats = {
    "num_nodes": num_nodes,

    "num_edges": num_edges,

    "num_features": num_features,

    "self_loops_in_data": n_self_loops,

    "edges_after_conv_add_self_loops": (
        num_edges + num_nodes
    ),

    "frac_nodes_indegree0": float(
        (indegree == 0).float().mean()
    ),

    "frac_labeled_test_nodes_indegree0": float(
        (indegree[te] == 0).float().mean()
    ),

    "frac_all_test_timestep_nodes_indegree0": float(
        (indegree[test_timestep_mask] == 0).float().mean()
    ),

    "directed_edges_preserved": True,

    "cross_timestep_edges": 0,
}


# Đếm số lượng tham số có thể huấn luyện
def n_params(model: nn.Module) -> int:
    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )



# Tính số tham số GAT
gat_for_count = EllipticGAT(**GAT_CFG)

gat_params = n_params(gat_for_count)



# Tìm Hidden phù hợp cho GCN-match
# Chọn hidden dimension có số tham số GCN
# gần bằng số tham số của GAT nhất.

MATCH_H = min(
    range(64, 1024),

    key=lambda hidden: abs(
        n_params(
            GCN(
                in_ch=num_features,
                hidden=hidden
            )
        ) - gat_params
    )
)


# Tính số tham số GCN-match
gcn_match_params = n_params(
    GCN(
        in_ch=num_features,
        hidden=MATCH_H
    )
)


match_relative_error = (
    abs(gcn_match_params - gat_params)
    / gat_params
)



# Thống kê số lượng tham số các mô hình
param_counts = {
    "RF": None,

    "RF_bal": None,

    "MLP": n_params(
        MLP(**MLP_CFG)
    ),

    "GCN": n_params(
        GCN(**GCN_CFG)
    ),

    "GCN_match": gcn_match_params,

    "GAT": gat_params,
}



# Kiểm tra self-loop của GCN và cả 3 GATConv layers
gat_loop_model = EllipticGAT(**GAT_CFG)

conv_self_loops = {
    "GCNConv": bool(
        GCNConv(
            num_features,
            GCN_CFG["hidden"]
        ).add_self_loops
    ),

    "GATConv_layer1": bool(
        gat_loop_model.conv1.add_self_loops
    ),

    "GATConv_layer2": bool(
        gat_loop_model.conv2.add_self_loops
    ),

    "GATConv_layer3": bool(
        gat_loop_model.conv3.add_self_loops
    ),
}


# Giải phóng các model tạm dùng để đếm tham số
del gat_for_count
del gat_loop_model

gc.collect()


# Kiểm tra điều kiện
if not all(conv_self_loops.values()):
    raise RuntimeError(
        "GCN và GAT chưa thống nhất self-loop: "
        f"{conv_self_loops}"
    )


if match_relative_error > 0.01:
    raise RuntimeError(
        "GCN-match chưa đạt sai lệch tham số <= 1%: "
        f"{match_relative_error:.4%}"
    )



# Hiển thị kết quả
print("GRAPH AND MODEL CONFIGURATION")


print(f"Device: {device}")

if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

print("\nPARAMETER COUNTS")

for name, count in param_counts.items():
    print(
        f"{name:<12}: "
        f"{count if count is not None else 'N/A'}"
    )

print(f"\nGCN-match hidden: {MATCH_H}")

print(
    f"Parameter difference: "
    f"{match_relative_error:.4%}"
)

print("\nSELF-LOOP CONFIGURATION")
for name, enabled in conv_self_loops.items():
    print(f"{name:<20}: {enabled}")

print("\nGRAPH STATISTICS")
for name, value in graph_stats.items():
    print(f"{name:<45}: {value}")


# 6. TRAIN NEURAL MODELS
def train_torch(model: nn.Module):
    """Train MLP/GCN/GAT; chọn checkpoint theo Validation AP."""

    n_licit = int((y[tr] == 0).sum())
    n_illicit = int((y[tr] == 1).sum())
    n_train = n_licit + n_illicit

    if n_licit == 0 or n_illicit == 0:
        raise ValueError("Train phải có đủ Licit và Illicit để tính class weights.")

    weights = torch.tensor(
        [n_train / (2 * n_licit), n_train / (2 * n_illicit)],
        dtype=torch.float32,
        device=device,
    )
    criterion = nn.NLLLoss(weight=weights)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=TRAIN_CFG["lr"],
        weight_decay=TRAIN_CFG["weight_decay"],
    )
    scheduler_cfg = {
        key: value
        for key, value in TRAIN_CFG["scheduler"].items()
        if key != "name"
    }
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        **scheduler_cfg,
    )

    best_ap = -float("inf")
    best_ap_for_patience = -float("inf")
    best_state = None
    best_epoch = 0
    best_epoch_lr = None
    best_train_loss = None
    wait = 0
    epochs_run = 0
    last_loss = float("nan")

    for epoch in range(1, args.epochs + 1):
        epochs_run = epoch
        lr_used = float(optimizer.param_groups[0]["lr"])

        model.train()
        optimizer.zero_grad(set_to_none=True)

        log_probs = model(x_d, ei_d)
        loss = criterion(log_probs[tr_d], y_d[tr_d])

        if not torch.isfinite(loss):
            raise RuntimeError(f"Training loss không hợp lệ ở epoch {epoch}: {loss.item()}")

        loss.backward()
        optimizer.step()
        last_loss = float(loss.item())

        model.eval()
        with torch.inference_mode():
            probabilities_all = model(x_d, ei_d)[:, 1].exp()
            if not torch.isfinite(probabilities_all).all():
                raise RuntimeError(f"Xác suất NaN/Inf ở epoch {epoch}.")
            probabilities = probabilities_all[va.to(device)].cpu().numpy()

        ap = float(average_precision_score(y_val, probabilities))
        if not np.isfinite(ap):
            raise RuntimeError(f"Validation AP không hợp lệ ở epoch {epoch}: {ap}")

        scheduler.step(ap)
        # 1. Lưu checkpoint nếu AP thực sự tốt hơn.
        if ap > best_ap:
            best_ap = ap
            best_epoch = epoch
            best_epoch_lr = lr_used
            best_train_loss = last_loss

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

        # 2. Early stopping chỉ tính tiến bộ có ý nghĩa.
        if ap > best_ap_for_patience + TRAIN_CFG["min_delta"]:
            best_ap_for_patience = ap
            wait = 0
        else:
            wait += 1

        if wait >= TRAIN_CFG["early_stopping_patience"]:
            break

    if best_state is None:
        raise RuntimeError("Không tạo được checkpoint hợp lệ (best_state rỗng).")

    model.load_state_dict(best_state)
    model.eval()

    with torch.inference_mode():
        probabilities_all = model(x_d, ei_d)[:, 1].exp()
        if not torch.isfinite(probabilities_all).all():
            raise RuntimeError("Checkpoint tốt nhất tạo ra xác suất NaN/Inf.")
        probabilities = probabilities_all.cpu().numpy()

    meta = {
        "best_epoch": int(best_epoch),
        "epochs_run": int(epochs_run),
        "best_val_ap": float(best_ap),
        "best_epoch_lr": float(best_epoch_lr),
        "best_train_loss": float(best_train_loss),
        "final_lr": float(optimizer.param_groups[0]["lr"]),
        "last_train_loss": float(last_loss),
        "early_stopped": bool(epochs_run < args.epochs),
    }
    return probabilities, meta
def run_torch(make_model):
    """Chạy một neural model và giải phóng bộ nhớ sau khi hoàn tất."""
    model = None
    try:
        model = make_model().to(device)
        return train_torch(model)
    except torch.cuda.OutOfMemoryError as exc:
        raise RuntimeError(
            "CUDA out of memory khi huấn luyện neural baseline. "
            "Thử giảm kích thước hidden/epochs hoặc chạy mô hình đó trên CPU."
        ) from exc
    finally:
        if model is not None:
            del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

# 7. RANDOM FOREST
def train_rf(seed: int, balanced: bool = False):
    class_weight = "balanced_subsample" if balanced else None
    rf = RandomForestClassifier(
        **RF_CFG,
        n_jobs=-1,
        random_state=seed,
        class_weight=class_weight,
    )
    rf.fit(x[tr].numpy(), y[tr].numpy())

    if not np.array_equal(rf.classes_, np.array([0, 1])):
        raise RuntimeError(f"Random Forest classes không đúng: {rf.classes_}")

    probabilities = rf.predict_proba(x.numpy())[:, 1]
    meta = {
        "model": "RandomForestClassifier",
        "random_state": int(seed),
        "n_estimators": RF_CFG["n_estimators"],
        "class_weight": class_weight,
    }
    return probabilities, meta

# 8. THRESHOLD SELECTION AND EVALUATION
def select_threshold(y_true, probabilities):
    """Chọn F1 tối đa trên Validation; hòa F1 thì ưu tiên Precision cao hơn."""
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities, dtype=float)

    if y_true.ndim != 1 or probabilities.ndim != 1 or len(y_true) != len(probabilities):
        raise ValueError("y_true và probabilities phải là vector cùng độ dài.")
    if not np.isfinite(probabilities).all():
        raise ValueError("Validation probabilities chứa NaN hoặc Inf.")
    if set(np.unique(y_true).tolist()) != {0, 1}:
        raise ValueError("Validation phải có đủ hai lớp 0 và 1.")

    precision, recall, thresholds = precision_recall_curve(
        y_true,
        probabilities,
        pos_label=1,
    )
    if len(thresholds) == 0:
        raise ValueError("Không tìm được threshold hợp lệ trên Validation.")

    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-12)
    )
    candidates = np.flatnonzero(
        np.isclose(f1_values, f1_values.max(), rtol=1e-12, atol=1e-12)
    )
    best_index = candidates[np.argmax(precision[:-1][candidates])]
    return float(thresholds[best_index])
def evaluate(prob_meta):
    probabilities, meta = prob_meta
    probabilities = np.asarray(probabilities, dtype=float)

    if probabilities.shape != (num_nodes,):
        raise ValueError(
            f"Model phải trả xác suất cho {num_nodes} node; nhận được {probabilities.shape}."
        )
    if not np.isfinite(probabilities).all():
        raise ValueError("Model probabilities chứa NaN hoặc Inf.")

    # Chỉ Validation được dùng để chọn threshold.
    threshold = select_threshold(y_val, probabilities[va_np])
    output = {"threshold": threshold, "meta": meta}

    for window_name, mask in WINDOWS:
        y_true = y[mask].numpy()
        y_prob = probabilities[mask.numpy()]

        if len(y_true) == 0 or set(np.unique(y_true).tolist()) != {0, 1}:
            raise ValueError(f"{window_name} không có đủ hai lớp để đánh giá.")
        if not np.isfinite(y_prob).all():
            raise ValueError(f"{window_name} có xác suất NaN/Inf.")

        prediction = (y_prob >= threshold).astype(np.int64)
        output[window_name] = {
            "num_samples": int(len(y_true)),
            "num_licit": int((y_true == 0).sum()),
            "num_illicit": int((y_true == 1).sum()),
            "prevalence": float(y_true.mean()),
            "ap": float(average_precision_score(y_true, y_prob)),
            "roc_auc": float(roc_auc_score(y_true, y_prob)),
            "precision": float(precision_score(y_true, prediction, zero_division=0)),
            "recall": float(recall_score(y_true, prediction, zero_division=0)),
            "f1": float(f1_score(y_true, prediction, zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, prediction)),
        }

    return output

# 9. CONFIDENCE INTERVAL
def ci95(values):
    """Mean, sample SD, lower and upper 95% t-interval bounds."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("ci95 cần ít nhất một giá trị.")
    if not np.isfinite(values).all():
        raise ValueError("Dữ liệu đưa vào ci95 có NaN hoặc Inf.")

    n = len(values)
    mean = float(values.mean())
    if n < 2:
        return mean, float("nan"), float("nan"), float("nan")

    sd = float(values.std(ddof=1))
    half_width = float(stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n))
    return mean, sd, mean - half_width, mean + half_width

# 10. MODEL REGISTRY AND MULTI-SEED EXPERIMENT
MODELS = {
    "RF": lambda seed: train_rf(seed, balanced=False),
    "RF-bal": lambda seed: train_rf(seed, balanced=True),
    "MLP": lambda seed: run_torch(lambda: MLP(**MLP_CFG)),
    "GCN": lambda seed: run_torch(lambda: GCN(**GCN_CFG)),
    "GCN-match": lambda seed: run_torch(
        lambda: GCN(in_ch=num_features, hidden=MATCH_H, out_ch=2, dropout=GCN_CFG["dropout"])
    ),
    "GAT": lambda seed: run_torch(lambda: EllipticGAT(**GAT_CFG)),
}

results = {name: [] for name in MODELS}

experiment_start = time.perf_counter()

for seed in SEEDS:
    print(f"\n--- SEED {seed} ---", flush=True)

    for model_name, run_model in MODELS.items():
        print(f"[{model_name}] chạy...", flush=True)
        set_seed(seed)
        run_result = evaluate(run_model(seed))
        run_result["seed"] = int(seed)
        run_result["model_name"] = model_name
        results[model_name].append(run_result)

        # Giải phóng cache trước mô hình kế tiếp.
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

experiment_seconds = time.perf_counter() - experiment_start

# 11. SUMMARY AND PAIRED COMPARISONS
metrics = ["ap", "roc_auc", "f1", "precision", "recall", "balanced_accuracy"]
metric_labels = {
    "ap": "AP",
    "roc_auc": "ROC-AUC",
    "f1": "F1",
    "precision": "Precision",
    "recall": "Recall",
    "balanced_accuracy": "Balanced Accuracy",
}

summary = {}
paired = {}

print(
    f"\nKẾT QUẢ: {len(SEEDS)} seeds {SEEDS}; "
    "mean ± sample SD (ddof=1), KTC 95% theo phân phối t."
)

for window_name, window_mask in WINDOWS:
    window_labels = y[window_mask].numpy()
    prevalence = float(window_labels.mean())

    print(
        f"\n[{window_name}] prevalence Illicit={prevalence:.4f}; "
        f"AP ngẫu nhiên kỳ vọng ≈ {prevalence:.4f}"
    )
    print(f"{'Model':<11}" + "".join(f"{metric_labels[m]:>23}" for m in metrics))

    for model_name, runs in results.items():
        row = f"{model_name:<11}"
        for metric in metrics:
            values = [run[window_name][metric] for run in runs]
            mean, sd, low, high = ci95(values)
            summary.setdefault(model_name, {}).setdefault(window_name, {})[metric] = {
                "mean": mean,
                "sd": sd,
                "ci95_low": low,
                "ci95_high": high,
            }
            row += f"{mean:>9.4f} ± {sd:.4f}"
        print(row)

    print("  Paired differences: GAT − baseline (ghép theo seed)")
    for model_name in [name for name in MODELS if name != "GAT"]:
        for metric in ["ap", "roc_auc", "f1"]:
            differences = [
                gat_run[window_name][metric] - base_run[window_name][metric]
                for gat_run, base_run in zip(results["GAT"], results[model_name])
            ]
            mean, sd, low, high = ci95(differences)
            paired.setdefault(model_name, {}).setdefault(window_name, {})[metric] = {
                "mean": mean,
                "sd": sd,
                "ci95_low": low,
                "ci95_high": high,
                "n_seeds": len(differences),
                "gat_wins": int(sum(value > 0 for value in differences)),
            }

        ap_diff = paired[model_name][window_name]["ap"]
        contains_zero = ap_diff["ci95_low"] <= 0 <= ap_diff["ci95_high"]
        note = " (KTC chứa 0)" if contains_zero else ""
        print(
            f"    GAT − {model_name:<9} AP: {ap_diff['mean']:+.4f} "
            f"[{ap_diff['ci95_low']:+.4f}, {ap_diff['ci95_high']:+.4f}] | "
            f"GAT thắng {ap_diff['gat_wins']}/{ap_diff['n_seeds']} seeds{note}"
        )

# 12. SAVE REPRODUCIBLE RESULTS
sha256 = hashlib.sha256()
with open(DATA_PATH, "rb") as data_file:
    for chunk in iter(lambda: data_file.read(1 << 20), b""):
        sha256.update(chunk)

config = {
    "arguments": vars(args),
    "seeds": SEEDS,
    "training": TRAIN_CFG,
    "random_forest": RF_CFG,
    "mlp": MLP_CFG,
    "gcn": GCN_CFG,
    "gcn_match": {
        "in_ch": num_features,
        "hidden": MATCH_H,
        "out_ch": 2,
        "dropout": GCN_CFG["dropout"],
        "relative_parameter_difference_vs_gat": match_relative_error,
    },
    "gat": GAT_CFG,
    "parameter_counts": param_counts,
    "convolution_add_self_loops": conv_self_loops,
    "graph_statistics": graph_stats,
    "temporal_split": {
        "train": [1, 29],
        "validation": [30, 34],
        "test": [35, 49],
        "test_windows": ["35-49", "35-42", "43-49"],
    },
    "threshold_rule": "Maximize Validation F1; ties resolved by higher Precision.",
    "statistics": (
        "Mean, sample SD (ddof=1), 95% t confidence interval; "
        "paired differences computed by matching seed."
    ),
    "data_file": {
        "path": str(DATA_PATH),
        "sha256": sha256.hexdigest(),
    },
    "versions": {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torch_geometric": torch_geometric.__version__,
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    },
    "device": str(device),
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "experiment_seconds": float(experiment_seconds),
}

SAVE_DIR = Path("saved_models")
SAVE_DIR.mkdir(parents=True, exist_ok=True)
RESULT_PATH = SAVE_DIR / "baseline_results.json"

with open(RESULT_PATH, "w", encoding="utf-8") as result_file:
    json.dump(
        {
            "config": config,
            "runs": results,
            "summary": summary,
            "paired_gat_minus": paired,
        },
        result_file,
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    )

print(f"\nĐã lưu kết quả: {RESULT_PATH.resolve()}")
print(f"Tổng thời gian thực nghiệm: {experiment_seconds:.2f} giây")
