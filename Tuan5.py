import copy
import csv
from pathlib import Path
import random
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, RandomSampler


# ==============================================================================
# 0. Cấu hình và thư viện
# ==============================================================================
SEED = 42
EPOCHS = 16
BATCH_SIZE = 128
LR = 1e-3
DATA_DIR = Path(__file__).resolve().parent / "Data_tuan_5"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs_tuan5"
SUMMARY_CSV = Path(__file__).resolve().parent / "cifar10_experiments_validation_summary.csv"


def seed_all(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==============================================================================
# 1 & 2. Dữ liệu ảnh, chia tập chống leakage và Data augmentation
# ==============================================================================
def sample_by_class(y, n_train, n_val, seed=SEED):
    rng = np.random.default_rng(seed)
    tr, va, te = [], [], []
    for label in np.unique(y):
        ids = np.where(y == label)[0]
        rng.shuffle(ids)
        assert len(ids) > n_train + n_val, "Cần ít nhất 1 mẫu test cho mỗi lớp"
        tr.extend(ids[:n_train])
        va.extend(ids[n_train:n_train + n_val])
        te.extend(ids[n_train + n_val:])
    return np.array(tr), np.array(va), np.array(te)


def read_cifar10_metadata(data_dir):
    with open(data_dir / "trainLabels.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    class_names = sorted({r["label"] for r in rows})
    label_to_id = {name: i for i, name in enumerate(class_names)}
    image_ids = np.array([int(r["id"]) for r in rows], dtype=np.int64)
    labels = np.array([label_to_id[r["label"]] for r in rows], dtype=np.int64)
    return image_ids, labels, class_names


def load_split_tensors(image_ids, labels, train_dir):
    # Lưu ảnh dạng uint8 (1 byte/pixel) giúp giảm 4 lần RAM so với float32
    x = torch.empty((len(image_ids), 3, 32, 32), dtype=torch.uint8)
    for i, img_id in enumerate(image_ids):
        with Image.open(train_dir / f"{img_id}.png") as im:
            arr = np.array(im.convert("RGB"), dtype=np.uint8)
        x[i] = torch.from_numpy(arr).permute(2, 0, 1)
    return x, torch.tensor(labels, dtype=torch.long)


def compute_channel_stats(x_u8, chunk_size=2048):
    # Tính mean/std theo chunk để không tạo bản sao float32 cho toàn bộ tập train
    n, c, h, w = x_u8.shape
    total_pixels = n * h * w
    sum_c = torch.zeros(c, dtype=torch.float64)
    sum_sq_c = torch.zeros(c, dtype=torch.float64)
    for start in range(0, n, chunk_size):
        chunk = x_u8[start:start + chunk_size].to(torch.float64) / 255.0
        sum_c += chunk.sum(dim=(0, 2, 3))
        sum_sq_c += chunk.square().sum(dim=(0, 2, 3))
    mean = sum_c / total_pixels
    var = (sum_sq_c / total_pixels - mean.square()).clamp_min(1e-12)
    return mean.float().view(c, 1, 1), var.sqrt().float().view(c, 1, 1)


def augment_batch(imgs, pad=4):
    """RandomCrop(padding=4, reflect) và RandomHorizontalFlip độc lập cho từng ảnh trong batch."""
    padded = F.pad(imgs, (pad, pad, pad, pad), mode="reflect")
    b, _, h, w = imgs.shape
    ys = torch.randint(0, 2 * pad + 1, (b,))
    xs = torch.randint(0, 2 * pad + 1, (b,))
    cropped = torch.stack([padded[i, :, ys[i]:ys[i] + h, xs[i]:xs[i] + w] for i in range(b)])
    flip = torch.rand(b) < 0.5
    cropped[flip] = cropped[flip].flip(-1)
    return cropped


class _ImageTensorDataset(Dataset):
    """Dataset nội bộ trả batch qua __getitems__, chỉ dùng thông qua make_loader()."""

    def __init__(self, x, y, mean, std, augment=False):
        self.x, self.y = x, y
        self.mean, self.std = mean, std
        self.augment = augment

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        image = self.x[idx].float() / 255.0
        if self.augment:
            image = augment_batch(image.unsqueeze(0))[0]
        return (image - self.mean) / self.std, self.y[idx]

    def __getitems__(self, indices):
        # Đọc và chuẩn hóa vector hóa cả batch để không lặp __getitem__ từng ảnh
        images = self.x[indices].float() / 255.0
        if self.augment:
            images = augment_batch(images)
        return (images - self.mean) / self.std, self.y[indices]


def _identity_collate(batch):
    return batch


def make_loader(x, y, mean, std, train=False, augment=False, batch_size=BATCH_SIZE):
    return DataLoader(
        _ImageTensorDataset(x, y, mean, std, augment=augment),
        batch_size=batch_size,
        shuffle=train,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        collate_fn=_identity_collate,
    )


# ==============================================================================
# 3. LeNet: thay từng thành phần của mạng (đầu vào RGB 3 × 32 × 32)
# ==============================================================================
class LeNet(nn.Module):
    def __init__(self, activation="tanh", pool="avg", batchnorm=False, dropout=0.0, n_classes=10):
        super().__init__()
        make_act = nn.Tanh if activation == "tanh" else nn.ReLU
        make_pool = nn.AvgPool2d if pool == "avg" else nn.MaxPool2d
        self.features = nn.Sequential(
            nn.Conv2d(3, 6, kernel_size=5),
            nn.BatchNorm2d(6) if batchnorm else nn.Identity(),
            make_act(),
            make_pool(2),
            nn.Conv2d(6, 16, kernel_size=5),
            nn.BatchNorm2d(16) if batchnorm else nn.Identity(),
            make_act(),
            make_pool(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 5 * 5, 120),
            make_act(),
            nn.Dropout(dropout),
            nn.Linear(120, 84),
            make_act(),
            nn.Dropout(dropout),
            nn.Linear(84, n_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))  # trả logits, không softmax trước CrossEntropyLoss


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ==============================================================================
# 4. Ba kiến trúc Modern CNN thu nhỏ (VGG-tiny, Inception-tiny, ResNet-tiny)
# ==============================================================================
def vgg_block(cin, cout, nconv=2):
    layers = []
    for j in range(nconv):
        layers += [
            nn.Conv2d(cin if j == 0 else cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(),
        ]
    return nn.Sequential(*layers, nn.MaxPool2d(2))


class VGGTiny(nn.Module):
    def __init__(self, n_classes=10):
        super().__init__()
        self.features = nn.Sequential(vgg_block(3, 32), vgg_block(32, 64), vgg_block(64, 128))
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        return self.head(self.features(x))


class InceptionBlock(nn.Module):
    def __init__(self, cin, branch_channels):
        super().__init__()
        c = branch_channels

        def cbr(a, b, k, p=0):
            return [nn.Conv2d(a, b, k, padding=p, bias=False), nn.BatchNorm2d(b), nn.ReLU()]

        self.b1 = nn.Sequential(*cbr(cin, c, 1))
        self.b3 = nn.Sequential(*cbr(cin, c, 1), *cbr(c, c, 3, p=1))
        self.b5 = nn.Sequential(*cbr(cin, c, 1), *cbr(c, c, 5, p=2))
        self.bp = nn.Sequential(nn.MaxPool2d(3, stride=1, padding=1), *cbr(cin, c, 1))

    def forward(self, x):
        return torch.cat([self.b1(x), self.b3(x), self.b5(x), self.bp(x)], dim=1)


class InceptionTiny(nn.Module):
    def __init__(self, n_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            InceptionBlock(16, 8),
            nn.MaxPool2d(2),
            InceptionBlock(32, 16),
            nn.MaxPool2d(2),
            InceptionBlock(64, 16),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        return self.head(self.features(x))


class ResidualBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.residual = nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
        )
        self.skip = (
            nn.Identity()
            if cin == cout and stride == 1
            else nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride=stride, bias=False),
                nn.BatchNorm2d(cout),
            )
        )
        self.act = nn.ReLU()

    def forward(self, x):
        return self.act(self.residual(x) + self.skip(x))


class ResNetTiny(nn.Module):
    def __init__(self, n_classes=10):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(),
        )
        self.blocks = nn.Sequential(
            ResidualBlock(16, 16),
            ResidualBlock(16, 32, stride=2),
            ResidualBlock(32, 32),
            ResidualBlock(32, 64, stride=2),
            ResidualBlock(64, 64),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        return self.head(self.blocks(self.stem(x)))


# ==============================================================================
# 5. Bộ hàm huấn luyện và đánh giá chuẩn hóa
# ==============================================================================
def train_one_epoch(model, dataloader, optimizer, criterion, device):
    """Huấn luyện đúng 1 epoch; tái dùng cho MLP/CNN/RNN phân loại."""
    model.train()
    total_loss = 0.0
    n_correct = 0
    n_samples = 0

    for x, y in dataloader:
        x = x.to(device)
        y = y.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        batch_size = y.size(0)
        total_loss += loss.item() * batch_size
        n_correct += (logits.argmax(dim=1) == y).sum().item()
        n_samples += batch_size

    if n_samples == 0:
        raise ValueError("Train DataLoader không được rỗng")
    return {"loss": total_loss / n_samples, "accuracy": n_correct / n_samples, "n_samples": n_samples}


@torch.inference_mode()
def evaluate(model, dataloader, criterion, device, return_predictions=False):
    """Đánh giá không cập nhật trọng số; dùng cho train sạch, validation và test_model."""
    model.eval()
    total_loss = 0.0
    n_correct = 0
    n_samples = 0
    y_true, y_pred = [], []

    for x, y in dataloader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        preds = logits.argmax(dim=1)

        batch_size = y.size(0)
        total_loss += loss.item() * batch_size
        n_correct += (preds == y).sum().item()
        n_samples += batch_size
        if return_predictions:
            y_true.extend(y.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())

    if n_samples == 0:
        raise ValueError("Eval DataLoader không được rỗng")
    metrics = {"loss": total_loss / n_samples, "accuracy": n_correct / n_samples, "n_samples": n_samples}
    if return_predictions:
        metrics["y_true"] = np.asarray(y_true, dtype=np.int64)
        metrics["y_pred"] = np.asarray(y_pred, dtype=np.int64)
    return metrics


def test_model(model, dataloader, criterion, device, class_names):
    """Đánh giá cuối trên test set; chỉ gọi đúng một lần sau khi đã chọn mô hình."""
    raw = evaluate(model, dataloader, criterion, device, return_predictions=True)
    labels = list(range(len(class_names)))
    cm = confusion_matrix(raw["y_true"], raw["y_pred"], labels=labels)
    report = classification_report(
        raw["y_true"], raw["y_pred"], labels=labels, target_names=class_names, zero_division=0
    )
    return {
        "loss": raw["loss"],
        "accuracy": raw["accuracy"],
        "n_samples": raw["n_samples"],
        "y_true": raw["y_true"],
        "y_pred": raw["y_pred"],
        "confusion_matrix": cm,
        "classification_report": report,
    }


def fit_model(model, train_loader, train_monitor_loader, val_loader, optimizer, criterion, device, epochs, run_name):
    history = []
    best_val_loss, best_state, best_epoch = float("inf"), None, 0
    print("epoch | opt_loss | train_loss | train_acc | val_loss | val_acc | best")
    print("-" * 78)

    for epoch in range(1, epochs + 1):
        opt = train_one_epoch(model, train_loader, optimizer, criterion, device)
        train = evaluate(model, train_monitor_loader, criterion, device)
        val = evaluate(model, val_loader, criterion, device)
        history.append({
            "epoch": epoch,
            "opt_loss": opt["loss"],
            "train_loss": train["loss"],
            "train_acc": train["accuracy"],
            "val_loss": val["loss"],
            "val_acc": val["accuracy"],
        })

        improved = np.isfinite(val["loss"]) and val["loss"] < best_val_loss
        if improved:
            best_val_loss = val["loss"]
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
        print(
            f"{epoch:02d}/{epochs:02d} | {opt['loss']:.4f}   | "
            f"{train['loss']:.4f}     | {train['accuracy']:.2%}  | "
            f"{val['loss']:.4f}   | {val['accuracy']:.2%}  | {'*' if improved else ''}",
            flush=True,
        )

    if best_state is None:
        raise RuntimeError(f"{run_name}: không có epoch nào có validation loss hữu hạn.")
    model.load_state_dict(best_state)
    return model, pd.DataFrame(history), best_epoch


def _save_and_close(fig, save_path):
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_single_run(name, history, save_path=None):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.6))
    axes[0].plot(history.epoch, history.train_acc * 100, label="Train sạch")
    axes[0].plot(history.epoch, history.val_acc * 100, label="Validation")
    axes[1].plot(history.epoch, history.train_loss, label="Train sạch")
    axes[1].plot(history.epoch, history.val_loss, label="Validation")
    axes[0].set(xlabel="Epoch", ylabel="Accuracy (%)", title="Accuracy")
    axes[1].set(xlabel="Epoch", ylabel="Cross-entropy loss", title="Loss")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend()
    fig.suptitle(f"Learning curves: {name}", weight="bold")
    fig.tight_layout()
    _save_and_close(fig, save_path)


@torch.inference_mode()
def collect_validation_predictions(model, dataloader, device):
    """Chỉ lưu bảng nhãn/xác suất theo thứ tự cố định của validation; không giữ bản sao ảnh."""
    if isinstance(dataloader.sampler, RandomSampler):
        raise ValueError("collect_validation_predictions yêu cầu DataLoader không shuffle (shuffle=False).")
    if getattr(dataloader.dataset, "augment", False):
        raise ValueError("Không được bật augmentation trên DataLoader validation.")

    model.eval()
    records = []
    sample_index = 0

    for images, labels in dataloader:
        logits = model(images.to(device))
        probabilities = torch.softmax(logits, dim=1)
        confidence, predictions = probabilities.max(dim=1)
        p_true = probabilities.gather(1, labels.to(device).unsqueeze(1)).squeeze(1)

        for true_label, pred_label, score, true_score in zip(
            labels.tolist(), predictions.cpu().tolist(), confidence.cpu().tolist(), p_true.cpu().tolist()
        ):
            records.append({
                "sample_index": sample_index,
                "true_label": int(true_label),
                "pred_label": int(pred_label),
                "confidence": float(score),
                "p_true": float(true_score),
                "correct": int(true_label) == int(pred_label),
            })
            sample_index += 1

    if not records:
        raise ValueError("DataLoader validation không được rỗng")
    return pd.DataFrame(records)


def plot_misclassified_images(
    details, val_images, class_names, *, max_examples=6, hardest_first=True, title="Validation", save_path=None
):
    assert len(val_images) == len(details), "val_images phải khớp số lượng và thứ tự validation details"
    wrong = details.loc[~details["correct"]].sort_values("confidence", ascending=not hardest_first).head(max_examples)
    if wrong.empty:
        print("Không có mẫu validation dự đoán sai để hiển thị.")
        return

    ncols = min(3, len(wrong))
    nrows = (len(wrong) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 3.4 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")

    for ax, sample in zip(axes.ravel(), wrong.itertuples(index=False)):
        ax.imshow(val_images[int(sample.sample_index)].permute(1, 2, 0))
        ax.set_title(
            f"Mẫu #{int(sample.sample_index)} | Thật: {class_names[sample.true_label]} → Đoán: {class_names[sample.pred_label]}\n"
            f"Confidence: {sample.confidence:.1%} | P(nhãn thật): {sample.p_true:.1%}",
            fontsize=9,
            color="firebrick",
        )
    label = "Sai nhưng rất tự tin" if hardest_first else "Sai với confidence thấp"
    fig.suptitle(f"{title} — {label} (VALIDATION)", fontsize=12, weight="bold")
    fig.tight_layout()
    _save_and_close(fig, save_path)


def analyze_validation_errors(
    model, dataloader, class_names, device, *, run_name="Model", max_examples=6, show_plot=True, save_path=None
):
    if not hasattr(dataloader.dataset, "x"):
        raise ValueError("DataLoader.dataset cần có thuộc tính .x để tra cứu ảnh validation dùng chung.")
    details = collect_validation_predictions(model, dataloader, device)
    wrong = details.loc[~details["correct"]]
    n_total, n_errors = len(details), len(wrong)
    print(f"\n--- PHÂN TÍCH MẪU SAI TRÊN VALIDATION — {run_name} ---")
    print(f"Sai {n_errors}/{n_total} mẫu ({n_errors / n_total:.2%}); đúng {(n_total - n_errors) / n_total:.2%}.")

    if n_errors:
        pairs = wrong.groupby(["true_label", "pred_label"]).size().sort_values(ascending=False).head(3)
        print("Các cặp nhầm lẫn phổ biến (lớp thật → lớp dự đoán):")
        for (true_id, pred_id), count in pairs.items():
            print(f"  {class_names[true_id]} → {class_names[pred_id]}: {count} mẫu")
        print(f"Confidence trung bình của các mẫu sai: {wrong['confidence'].mean():.2%}")
    else:
        print("Không có cặp nhầm lẫn trong validation tại checkpoint này.")

    if show_plot and n_errors:
        plot_misclassified_images(
            details, dataloader.dataset.x, class_names,
            max_examples=max_examples, hardest_first=True, title=run_name, save_path=save_path,
        )

    return {"details": details, "n_errors": n_errors, "n_total": n_total}


def run_experiment(
    name, model_factory, *, loaders, criterion, class_names, device,
    results, histories, best_models, val_analyses,
    use_aug=False, wd=0.0, epochs=EPOCHS, seed=SEED, show_plot=True, output_dir=None
):
    if name in histories:
        raise ValueError(f"Tên thí nghiệm đã tồn tại: {name}")
    seed_all(seed)
    model = model_factory().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=wd)
    dl_train = loaders["train_aug"] if use_aug else loaders["train_plain"]

    start = time.perf_counter()
    print(f"\n=== {name} ===")
    print(f"params={count_params(model):,} | augmentation={use_aug} | weight_decay={wd:g} | lr={LR} | epochs={epochs}")
    model, history, best_epoch = fit_model(
        model, dl_train, loaders["train_clean"], loaders["val"], optimizer, criterion, device, epochs, run_name=name
    )
    seconds = time.perf_counter() - start

    train = evaluate(model, loaders["train_clean"], criterion, device)
    val = evaluate(model, loaders["val"], criterion, device)
    row = {
        "model": name,
        "parameters": count_params(model),
        "best_epoch": best_epoch,
        "train_acc": train["accuracy"],
        "val_acc": val["accuracy"],
        "val_loss": val["loss"],
        "gap": train["accuracy"] - val["accuracy"],
        "seconds": round(seconds, 2),
    }
    histories[name] = history
    results.append(row)
    print(
        f"\nCHECKPOINT được chọn: epoch {best_epoch:02d} | train_acc={train['accuracy']:.2%} | "
        f"val_acc={val['accuracy']:.2%} | val_loss={val['loss']:.4f} | gap={row['gap']:+.2%}"
    )
    slug = name.split()[0].lower()
    if show_plot:
        plot_single_run(name, history, save_path=(output_dir / f"{slug}_curves.png") if output_dir else None)

    analysis = analyze_validation_errors(
        model, loaders["val"], class_names, device, run_name=name, max_examples=6, show_plot=show_plot,
        save_path=(output_dir / f"{slug}_val_errors.png") if output_dir else None,
    )
    row["val_errors"] = analysis["n_errors"]
    val_analyses[name] = analysis
    best_models[name] = model.cpu()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return row


def main():
    seed_all(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    print(f"PyTorch {torch.__version__} | Device = {device} | Seed = {SEED} | Epochs = {EPOCHS}")

    # 1. Đọc Data_tuan_5 và chia train/validation/test chống data leakage
    image_ids, labels, class_names = read_cifar10_metadata(DATA_DIR)
    train_dir = DATA_DIR / "train"
    it, iv, ie = sample_by_class(labels, n_train=4000, n_val=500, seed=SEED)
    X_train, y_train = load_split_tensors(image_ids[it], labels[it], train_dir)
    X_val, y_val = load_split_tensors(image_ids[iv], labels[iv], train_dir)
    X_test, y_test = load_split_tensors(image_ids[ie], labels[ie], train_dir)

    # Tính mean/std chỉ trên train theo từng chunk để tránh data leakage và tiết kiệm RAM
    mu, sigma = compute_channel_stats(X_train)
    print(f"Train/Val/Test: {len(y_train):,}/{len(y_val):,}/{len(y_test):,} | Tensor = {tuple(X_train.shape)} ({X_train.dtype})")
    print(f"Mean train = {mu.flatten().tolist()} | Std train = {sigma.flatten().tolist()}")

    fig, axes = plt.subplots(2, 5, figsize=(11, 4.8))
    for c, ax in enumerate(axes.flat):
        idx = int((y_train == c).nonzero(as_tuple=True)[0][0])
        ax.imshow(X_train[idx].permute(1, 2, 0))
        ax.set_title(class_names[c], fontsize=10)
        ax.axis("off")
    fig.suptitle("Mỗi lớp một ảnh train Data_tuan_5; input CNN = 3×32×32")
    fig.tight_layout()
    _save_and_close(fig, OUTPUT_DIR / "01_train_samples.png")

    # 2. Data augmentation và DataLoader (validation dùng thứ tự cố định khớp X_val)
    loaders = {
        "train_clean": make_loader(X_train, y_train, mu, sigma, train=False, augment=False),
        "train_plain": make_loader(X_train, y_train, mu, sigma, train=True, augment=False),
        "train_aug": make_loader(X_train, y_train, mu, sigma, train=True, augment=True),
        "val": make_loader(X_val, y_val, mu, sigma, train=False, augment=False),
        "test": make_loader(X_test, y_test, mu, sigma, train=False, augment=False),
    }

    seed_all(SEED)
    preview_ids = [
        int((y_train == 0).nonzero(as_tuple=True)[0][0]),
        int((y_train == 1).nonzero(as_tuple=True)[0][0]),
    ]
    fig, axs = plt.subplots(2, 6, figsize=(12, 4.6))
    for row, idx in enumerate(preview_ids):
        original = X_train[idx]
        axs[row, 0].imshow(original.permute(1, 2, 0))
        axs[row, 0].set_title(f"Gốc: {class_names[int(y_train[idx])]}")
        for col in range(1, 6):
            aug_img = augment_batch(original.unsqueeze(0).float() / 255.0)[0]
            axs[row, col].imshow(aug_img.permute(1, 2, 0))
            axs[row, col].set_title(f"Aug {col}")
        for ax in axs[row]:
            ax.axis("off")
    fig.suptitle("Một nhãn, nhiều quan sát huấn luyện (Data_tuan_5)")
    fig.tight_layout()
    _save_and_close(fig, OUTPUT_DIR / "02_augmentation_preview.png")

    # 3 & 4. Kiểm tra shape và số tham số của 4 kiến trúc
    models_for_shape = {
        "LeNet": LeNet(n_classes=len(class_names)),
        "VGG-tiny": VGGTiny(n_classes=len(class_names)),
        "Inception-tiny": InceptionTiny(n_classes=len(class_names)),
        "ResNet-tiny": ResNetTiny(n_classes=len(class_names)),
    }
    shape_rows = []
    for name, net in models_for_shape.items():
        with torch.no_grad():
            out = net.eval()(torch.zeros(2, 3, 32, 32))
        shape_rows.append({"model": name, "logits_shape": str(tuple(out.shape)), "params": count_params(net)})
    print("\nKIỂM TRA SHAPE & THAM SỐ:")
    print(pd.DataFrame(shape_rows).to_string(index=False))

    # 6 & 7. Chạy riêng từng thí nghiệm E0–E4 (LeNet) và M1–M3 (Modern CNN)
    criterion = nn.CrossEntropyLoss()
    results, histories, best_models, val_analyses = [], {}, {}, {}
    experiments = [
        ("E0 LeNet Tanh+Avg", lambda: LeNet("tanh", "avg", n_classes=len(class_names)), False, 0.0),
        ("E1 LeNet ReLU+Max", lambda: LeNet("relu", "max", n_classes=len(class_names)), False, 0.0),
        ("E2 LeNet +Dropout+WD", lambda: LeNet("relu", "max", dropout=0.35, n_classes=len(class_names)), False, 1e-3),
        ("E3 LeNet +Augmentation", lambda: LeNet("relu", "max", dropout=0.35, n_classes=len(class_names)), True, 1e-3),
        ("E4 LeNet +BatchNorm", lambda: LeNet("relu", "max", batchnorm=True, dropout=0.35, n_classes=len(class_names)), True, 1e-3),
        ("M1 VGG-tiny", lambda: VGGTiny(n_classes=len(class_names)), True, 1e-3),
        ("M2 Inception-tiny", lambda: InceptionTiny(n_classes=len(class_names)), True, 1e-3),
        ("M3 ResNet-tiny", lambda: ResNetTiny(n_classes=len(class_names)), True, 1e-3),
    ]
    for exp_name, factory, use_aug, wd in experiments:
        run_experiment(
            exp_name, factory,
            loaders=loaders, criterion=criterion, class_names=class_names, device=device,
            results=results, histories=histories, best_models=best_models, val_analyses=val_analyses,
            use_aug=use_aug, wd=wd, epochs=EPOCHS, seed=SEED, show_plot=True, output_dir=OUTPUT_DIR,
        )

    # 8. Tổng hợp 8 thí nghiệm theo validation loss (chưa xem test)
    summary_df = pd.DataFrame(results).sort_values(["val_loss", "val_acc"], ascending=[True, False]).reset_index(drop=True)
    summary_display = summary_df.copy()
    for col in ["train_acc", "val_acc", "gap"]:
        summary_display[col] = (summary_display[col] * 100).round(2)
    summary_display["val_loss"] = summary_display["val_loss"].round(4)
    print("\nBẢNG TỔNG HỢP ĐỦ 8 THÍ NGHIỆM (xếp hạng theo validation loss):")
    print(summary_display.to_string(index=False))
    summary_df.to_csv(SUMMARY_CSV, index=False)
    print(f"Đã lưu bảng validation: {SUMMARY_CSV}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    for name, h in histories.items():
        axes[0].plot(h.epoch, h.val_acc * 100, label=name)
        axes[1].plot(h.epoch, h.val_loss, label=name)
    axes[0].set(title="Validation accuracy — tất cả 8 thí nghiệm", xlabel="Epoch", ylabel="Accuracy (%)")
    axes[1].set(title="Validation loss — tất cả 8 thí nghiệm", xlabel="Epoch", ylabel="Cross-entropy")
    for ax in axes:
        ax.grid(alpha=0.25)
    axes[1].legend(fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    _save_and_close(fig, OUTPUT_DIR / "03_all_experiments_val_curves.png")

    ordered = pd.DataFrame(results).set_index("model")
    print("\nSO SÁNH CÁC BƯỚC LE-NET (điểm phần trăm trên validation):")
    for a, b, label in [
        ("E0 LeNet Tanh+Avg", "E1 LeNet ReLU+Max", "ReLU + MaxPool"),
        ("E1 LeNet ReLU+Max", "E2 LeNet +Dropout+WD", "Dropout + weight decay"),
        ("E2 LeNet +Dropout+WD", "E3 LeNet +Augmentation", "thêm augmentation"),
        ("E3 LeNet +Augmentation", "E4 LeNet +BatchNorm", "thêm BatchNorm"),
    ]:
        delta = 100 * (ordered.loc[b, "val_acc"] - ordered.loc[a, "val_acc"])
        print(f"{a[:2]} → {b[:2]} ({label}): {delta:+.2f} pp")

    # 9. Phân tích sâu lỗi dự đoán trên VALIDATION — trước khi đánh giá test
    best_name = summary_df.loc[0, "model"]
    best_val_analysis = val_analyses[best_name]
    val_details = best_val_analysis["details"]

    print("\nMÔ HÌNH ĐƯỢC CHỌN BẰNG VALIDATION LOSS:", best_name)
    print(
        f"Tổng mẫu validation: {len(val_details)} | Dự đoán sai: {best_val_analysis['n_errors']} | "
        f"Tỷ lệ sai: {best_val_analysis['n_errors'] / len(val_details):.2%}"
    )

    per_class = val_details.groupby("true_label", as_index=False).agg(n_samples=("correct", "size"), n_correct=("correct", "sum"))
    per_class["n_errors"] = per_class["n_samples"] - per_class["n_correct"]
    per_class["error_rate_pct"] = (100 * per_class["n_errors"] / per_class["n_samples"]).round(2)
    per_class["class_name"] = per_class["true_label"].map(lambda idx: class_names[idx])
    per_class = per_class[["class_name", "n_samples", "n_errors", "error_rate_pct"]].sort_values(
        ["error_rate_pct", "n_errors"], ascending=False
    ).reset_index(drop=True)
    print("\nBẢNG LỖI THEO LỚP — VALIDATION:")
    print(per_class.to_string(index=False))

    cm_val = confusion_matrix(val_details["true_label"], val_details["pred_label"], labels=list(range(len(class_names))))
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    ConfusionMatrixDisplay(cm_val, display_labels=class_names).plot(
        ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False, values_format="d"
    )
    ax.set_title(f"Confusion matrix — VALIDATION — {best_name}")
    fig.tight_layout()
    _save_and_close(fig, OUTPUT_DIR / "04_best_val_confusion_matrix.png")

    # 9.1. Đối chiếu Nhóm A (sai tự tin cao) và Nhóm B (sai confidence thấp) trên validation
    plot_misclassified_images(
        val_details, X_val, class_names,
        max_examples=6, hardest_first=True, title=f"{best_name} — Nhóm A",
        save_path=OUTPUT_DIR / "05_best_val_errors_group_a.png",
    )
    plot_misclassified_images(
        val_details, X_val, class_names,
        max_examples=6, hardest_first=False, title=f"{best_name} — Nhóm B",
        save_path=OUTPUT_DIR / "06_best_val_errors_group_b.png",
    )

    # 10. Đánh giá TEST CUỐI — chỉ gọi test_model() đúng một lần
    best_model = best_models[best_name].to(device)
    final_test = test_model(best_model, loaders["test"], criterion, device, class_names)
    print("\nMÔ HÌNH CHỌN THEO VALIDATION:", best_name)
    print(f"Validation loss = {summary_df.loc[0, 'val_loss']:.4f} | Validation accuracy = {summary_df.loc[0, 'val_acc']:.2%}")
    print(f"TEST loss = {final_test['loss']:.4f} | TEST accuracy = {final_test['accuracy']:.2%} | n_test = {final_test['n_samples']}")
    print("\nCLASSIFICATION REPORT (chỉ mô hình cuối):")
    print(final_test["classification_report"])

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ConfusionMatrixDisplay(final_test["confusion_matrix"], display_labels=class_names).plot(
        ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False, values_format="d"
    )
    ax.set_title(f"Confusion matrix — TEST — {best_name}")
    fig.tight_layout()
    _save_and_close(fig, OUTPUT_DIR / "07_final_test_confusion_matrix.png")

    # 11. Quan sát feature maps lớp Conv2d đầu tiên sau khi đã đánh giá xong
    first_conv = next(m for m in best_model.modules() if isinstance(m, nn.Conv2d))
    best_model.eval()
    example_img, _ = loaders["test"].dataset[0]
    with torch.no_grad():
        maps = first_conv(example_img.unsqueeze(0).to(device)).cpu()[0]
    num_show = min(8, maps.shape[0])
    fig, axs = plt.subplots(1, num_show + 1, figsize=(2 * (num_show + 1), 2.3))
    axs[0].imshow(X_test[0].permute(1, 2, 0))
    axs[0].set_title("Ảnh gốc")
    axs[0].axis("off")
    for j in range(num_show):
        axs[j + 1].imshow(maps[j], cmap="viridis")
        axs[j + 1].set_title(f"Filter {j + 1}")
        axs[j + 1].axis("off")
    fig.suptitle(f"Feature maps lớp conv đầu — {best_name}")
    fig.tight_layout()
    _save_and_close(fig, OUTPUT_DIR / "08_first_conv_feature_maps.png")
    print("Shape output conv đầu tiên:", tuple(maps.shape))
    print(f"Đã lưu các biểu đồ tại: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
