"""Bài 6, mục 13. Phân loại biến thể máy bay với EfficientNet-B0.

Chạy toàn bộ bài: python buoi6_2.py
Lệnh dùng trên GPU của buổi thực hành: python buoi6_2.py --micro-batch-size 16 --bf16
Các mục 0–11 tương ứng với notebook. Bốn thí nghiệm dùng seed 42 và
ngân sách 5/25/5/5 epoch. Chọn checkpoint theo loss trên validation, sau đó
đánh giá trên test. Kết quả được lưu trong thư mục buoi6_2_outputs.
"""

# %% 0. Thiết lập thí nghiệm
import argparse
import copy
import random
import tempfile
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Lưu biểu đồ khi chạy file .py trên Colab hoặc terminal.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, models, transforms

SEED = 42
BASE_DIR = Path(__file__).resolve().parent
WEIGHTS = models.EfficientNet_B0_Weights.IMAGENET1K_V1
STRATEGIES = ("Scratch", "Linear Probe", "Partial FT", "Full FT")


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# %% 1. FGVC-Aircraft có 100 biến thể máy bay, khoảng 33 ảnh train mỗi lớp.
# Nguồn dữ liệu: https://www.robots.ox.ac.uk/~vgg/data/fgvc-aircraft/
# ImageNet cung cấp đặc trưng thị giác ban đầu. Để phân biệt các biến thể gần
# nhau, ta so sánh việc giữ cố định, tinh chỉnh hoặc học lại những đặc trưng đó.
def crop_footer(image):
    """Bỏ dải ghi công 20 pixel ở mép dưới ảnh trước khi đổi kích thước."""
    if image.height <= 20:
        return image
    return image.crop((0, 0, image.width, image.height - 20))


# %% 2. Tạo các tập dữ liệu, kiểm tra batch và hiển thị ảnh mẫu
def make_loader(root, split, batch_size, device, *, clean=False, download=True):
    preprocessing = WEIGHTS.transforms()
    augment = split == "train" and not clean
    steps = [crop_footer]
    if augment:
        steps.extend([
            transforms.RandomResizedCrop(
                224, scale=(0.72, 1.0), interpolation=preprocessing.interpolation
            ),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.12),
            transforms.ToTensor(),
            transforms.Normalize(preprocessing.mean, preprocessing.std),
        ])
    else:
        steps.append(preprocessing)

    dataset = datasets.FGVCAircraft(
        root, split=split, annotation_level="variant",
        transform=transforms.Compose(steps), download=download,
    )
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=augment,
        drop_last=(augment and len(dataset) % batch_size == 1),
        num_workers=2, pin_memory=(device.type == "cuda"),
    )


def save_examples(dataset, indices, path, title, predictions=None):
    prep = WEIGHTS.transforms()
    fig, axes = plt.subplots(2, 5 if predictions is None else 4, figsize=(15, 6))
    for ax in axes.flat:
        ax.axis("off")
    for ax, idx in zip(axes.flat, indices):
        image, target = dataset[int(idx)]
        rgb = image.permute(1, 2, 0).numpy() * prep.std + prep.mean
        ax.imshow(rgb.clip(0, 1))
        label = dataset.classes[int(target)]
        if predictions is not None:
            label = f"Thật: {label}\nDự đoán: {dataset.classes[predictions[int(idx)]]}"
        ax.set_title(label, fontsize=9)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# %% 3. Backbone, bộ phân loại và các nhóm tham số được học
def build_model(num_classes, strategy="Partial FT", *, pretrained=True):
    if strategy not in STRATEGIES:
        raise ValueError(f"Chiến lược không hợp lệ: {strategy}")
    weights = WEIGHTS if pretrained and strategy != "Scratch" else None
    model = models.efficientnet_b0(weights=weights)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    if strategy == "Linear Probe":
        model.features.requires_grad_(False)
    elif strategy == "Partial FT":
        model.features[:-2].requires_grad_(False)
    return model


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "frozen": total - trainable}


def build_optimizer(model, strategy):
    if strategy not in STRATEGIES:
        raise ValueError(f"Chiến lược không hợp lệ: {strategy}")
    if strategy in ("Scratch", "Linear Probe"):
        lr, wd = (1e-3, 1e-4) if strategy == "Scratch" else (3e-3, 1e-3)
        params = [p for p in model.parameters() if p.requires_grad]
        return torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    groups = [
        {"params": model.features[-2:].parameters(), "lr": 1e-4},
        {"params": model.classifier.parameters(), "lr": 1e-3},
    ]
    if strategy == "Full FT":
        groups.extend([
            {"params": model.features[:5].parameters(), "lr": 1e-5},
            {"params": model.features[5:-2].parameters(), "lr": 3e-5},
        ])
    return torch.optim.AdamW(groups, weight_decay=1e-4)


# %% 4. Huấn luyện và đánh giá dùng chung cho cả bốn thí nghiệm
def _to_device(tensor, device):
    if tensor.ndim == 4:
        return tensor.to(device, non_blocking=True, memory_format=torch.channels_last)
    return tensor.to(device, non_blocking=True)


def _split_sizes(batch_len, chunk_size, bn_training):
    sizes = [chunk_size] * (batch_len // chunk_size)
    if batch_len % chunk_size:
        sizes.append(batch_len % chunk_size)
    if bn_training and len(sizes) >= 2 and sizes[-1] == 1:
        if chunk_size >= 3:
            sizes[-2], sizes[-1] = chunk_size - 1, 2
        else:
            sizes[-2:] = [sizes[-2] + 1]
    return sizes


def train_epoch(model, loader, optimizer, criterion, device, strategy, micro_batch_size, bf16):
    if micro_batch_size is not None and micro_batch_size < 1:
        raise ValueError(f"micro_batch_size phải >= 1, nhận được: {micro_batch_size}")
    model.train()
    if strategy in ("Linear Probe", "Partial FT"):
        if hasattr(model, "features"):
            frozen = model.features if strategy == "Linear Probe" else model.features[:-2]
            frozen.eval()
        # Giữ nguyên running mean/variance của mọi BatchNorm như trong notebook.
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()

    bn_training = any(isinstance(m, nn.BatchNorm2d) and m.training for m in model.modules())
    if bn_training and micro_batch_size is not None and micro_batch_size < 2:
        raise ValueError("BatchNorm ở chế độ train cần micro_batch_size >= 2.")

    total_loss, total_seen = 0.0, 0
    for inputs, labels in loader:
        if bn_training and len(labels) < 2:
            raise ValueError("BatchNorm ở chế độ train cần ít nhất 2 mẫu mỗi batch.")
        optimizer.zero_grad(set_to_none=True)
        # Trên GPU ít VRAM, cộng gradient của các phần trước một bước AdamW.
        # Chia theo số ảnh thực để batch cuối cũng có trọng số đúng.
        chunk_size = micro_batch_size or len(labels)
        sizes = _split_sizes(len(labels), chunk_size, bn_training)
        for x, y in zip(inputs.split(sizes), labels.split(sizes)):
            x = _to_device(x, device)
            y = _to_device(y, device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                loss = criterion(model(x), y)
            (loss * (len(y) / len(labels))).backward()
            total_loss += loss.item() * len(y)
        optimizer.step()
        total_seen += labels.size(0)
    if total_seen == 0:
        raise ValueError("DataLoader huấn luyện rỗng (0 mẫu).")
    return total_loss / total_seen


@torch.inference_mode()
def evaluate(model, loader, criterion, device, num_classes):
    if num_classes < 1:
        raise ValueError(f"num_classes phải >= 1, nhận được: {num_classes}")
    reduction = getattr(criterion, "reduction", "mean")
    if reduction not in ("mean", "sum"):
        raise ValueError(f"criterion.reduction không hỗ trợ: {reduction}")
    model.to(device).eval()
    targets, predictions = [], []
    total_loss, correct_top5 = 0.0, 0
    k = min(5, num_classes)
    for inputs, labels in loader:
        inputs = _to_device(inputs, device)
        labels = _to_device(labels, device)
        logits = model(inputs)
        batch_loss = criterion(logits, labels).item()
        total_loss += batch_loss if reduction == "sum" else batch_loss * labels.size(0)
        top5 = logits.topk(k, dim=1).indices
        correct_top5 += (top5 == labels[:, None]).any(dim=1).sum().item()
        targets.extend(labels.tolist())
        predictions.extend(logits.argmax(dim=1).tolist())

    if not targets:
        raise ValueError("DataLoader đánh giá rỗng (0 mẫu).")
    targets, predictions = np.array(targets), np.array(predictions)
    metrics = {
        "loss": total_loss / len(targets),
        "top1": float(np.mean(targets == predictions)),
        "macro_f1": float(f1_score(targets, predictions, labels=range(num_classes),
                                  average="macro", zero_division=0)),
        "top5": correct_top5 / len(targets),
    }
    return metrics, targets, predictions


def fit(model, strategy, train, val, epochs, device, num_classes, micro_batch_size, bf16):
    """Khôi phục epoch có validation loss thấp nhất trước khi so sánh mô hình."""
    model.to(device)
    optimizer = build_optimizer(model, strategy)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    criterion = nn.CrossEntropyLoss()
    history, best_state = [], None
    best_loss, best_epoch = float("inf"), 0
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        train_loss = train_epoch(model, train, optimizer, criterion, device, strategy,
                                 micro_batch_size, bf16)
        metrics, _, _ = evaluate(model, val, criterion, device, num_classes)
        row = {"strategy": strategy, "epoch": epoch, "train_loss": train_loss,
               **{f"val_{key}": value for key, value in metrics.items()}}
        history.append(row)
        print(f"{strategy} {epoch}/{epochs} | train loss {train_loss:.4f} | "
              f"val loss {metrics['loss']:.4f} | top-1 {metrics['top1']:.2%} | "
              f"macro-F1 {metrics['macro_f1']:.4f} | top-5 {metrics['top5']:.2%}")
        if metrics["loss"] < best_loss:
            best_loss, best_epoch = metrics["loss"], epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        scheduler.step()
        if epoch - best_epoch >= 4:
            print(f"{strategy} dừng sớm tại epoch {epoch}.")
            break
    if best_state is None:
        raise RuntimeError(f"{strategy} không có checkpoint với validation loss hữu hạn.")
    model.load_state_dict(best_state)
    summary = dict(history[best_epoch - 1], fit_seconds=round(time.perf_counter() - start, 2))
    return history, summary


# Hàm dùng ở mục 6 để lưu một vector 1280 chiều cố định cho mỗi ảnh.
# Dùng no_grad (không dùng inference_mode) để tensor đầu ra vẫn tham gia autograd ở Linear Probe.
@torch.no_grad()
def cache_features(model, loader, device):
    model.eval()
    vectors, labels = [], []
    for images, targets in loader:
        features = model.features(_to_device(images, device))
        vectors.append(model.avgpool(features).flatten(1).cpu())
        labels.append(targets)
    if not vectors:
        raise ValueError("Loader trích xuất đặc trưng rỗng.")
    return TensorDataset(torch.cat(vectors), torch.cat(labels))


# %% 5–8. Bốn thí nghiệm độc lập, chạy theo thứ tự trong notebook.
def run_experiments(train, clean_train, val, args, device):
    num_classes = len(train.dataset.classes)
    histories, summaries, models_by_strategy = [], [], {}
    for strategy in STRATEGIES:
        set_seed()
        # 5. Scratch khởi tạo ngẫu nhiên. Ba chiến lược còn lại bắt đầu từ ImageNet.
        # 7. Partial FT mở features[7:] và classifier, giữ thống kê BatchNorm.
        # 8. Full FT mở toàn mạng với bốn mức learning rate trong build_optimizer.
        model = build_model(num_classes, strategy).to(device, memory_format=torch.channels_last)
        counts = count_parameters(model)
        print(f"\n{strategy} | tham số {counts}")
        train_data, val_data, learner = train, val, model
        epochs, cache_seconds = args.epochs, 0.0
        micro_batch_size, bf16 = args.micro_batch_size, args.bf16
        if strategy == "Linear Probe":
            start = time.perf_counter()
            train_vectors = cache_features(model, clean_train, device)
            val_vectors = cache_features(model, val, device)
            cache_seconds = round(time.perf_counter() - start, 2)
            print("Embeddings train/val:", train_vectors.tensors[0].shape,
                  val_vectors.tensors[0].shape)
            if train_vectors.tensors[0].shape != (len(clean_train.dataset), 1280):
                raise ValueError(
                    f"Kích thước embedding train không hợp lệ: {tuple(train_vectors.tensors[0].shape)}"
                )
            if val_vectors.tensors[0].shape != (len(val.dataset), 1280):
                raise ValueError(
                    f"Kích thước embedding val không hợp lệ: {tuple(val_vectors.tensors[0].shape)}"
                )
            if torch.unique(train_vectors.tensors[1]).numel() != num_classes:
                raise ValueError("Tập train thiếu một số lớp mục tiêu.")
            train_data = DataLoader(train_vectors, batch_size=128, shuffle=True)
            val_data = DataLoader(val_vectors, batch_size=256)
            # Cùng một lớp Linear được dùng khi học từ cache và khi suy luận từ ảnh.
            learner = model.classifier[1]
            epochs = args.probe_epochs
            micro_batch_size, bf16 = None, False
        history, summary = fit(learner, strategy, train_data, val_data,
                               epochs, device, num_classes, micro_batch_size, bf16)
        histories.extend(history)
        summaries.append(dict(summary, **counts, cache_seconds=cache_seconds))
        models_by_strategy[strategy] = model.cpu().eval()
    return pd.DataFrame(histories), pd.DataFrame(summaries), models_by_strategy


# %% 9. So sánh trên validation và vẽ các đường học
def compare(histories, summaries, output):
    table = summaries.sort_values(["val_loss", "val_macro_f1"], ascending=[True, False])
    table.to_csv(output / "validation_comparison.csv", index=False)
    histories.to_csv(output / "history.csv", index=False)
    print("\nKết quả validation theo loss tăng dần:\n", table.round(4).to_string(index=False))
    fig, (acc_ax, loss_ax) = plt.subplots(1, 2, figsize=(14, 5))
    for strategy, rows in histories.groupby("strategy", sort=False):
        line, = acc_ax.plot(rows.epoch, rows.val_top1, marker=".", label=strategy)
        loss_ax.plot(rows.epoch, rows.train_loss, "--", color=line.get_color(),
                     label=f"{strategy} train")
        loss_ax.plot(rows.epoch, rows.val_loss, color=line.get_color(),
                     label=f"{strategy} val")
    acc_ax.set(xlabel="Epoch", ylabel="Top-1", title="Accuracy trên validation", ylim=(0, 1))
    loss_ax.set(xlabel="Epoch", ylabel="Cross-entropy", title="Loss trên train và validation")
    for ax in (acc_ax, loss_ax):
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / "learning_curves.png")
    plt.close(fig)
    return table.iloc[0]


# %% 10. Đánh giá test một lần, phân tích theo lớp và xem các ảnh sai
def report_test(model, strategy, loader, device, output):
    dataset = loader.dataset
    classes = dataset.classes
    metrics, targets, predictions = evaluate(model, loader, nn.CrossEntropyLoss(),
                                             device, len(classes))
    report = pd.DataFrame([dict(strategy=strategy, n_test=len(targets), **metrics)])
    report.to_csv(output / "final_test_metrics.csv", index=False)
    print("\nKết quả test:\n", report.round(4).to_string(index=False))

    labels = np.arange(len(classes))
    cm = confusion_matrix(targets, predictions, labels=labels)
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm, cmap="Blues", interpolation="nearest")
    ax.set(title=f"Ma trận nhầm lẫn — {strategy}", xlabel="ID lớp dự đoán", ylabel="ID lớp thật")
    fig.colorbar(im, ax=ax, label="Số ảnh")
    fig.tight_layout()
    fig.savefig(output / "confusion_matrix.png")
    plt.close(fig)

    scores = classification_report(targets, predictions, labels=labels, target_names=classes,
                                   zero_division=0, output_dict=True)
    per_class = pd.DataFrame(scores).T.loc[classes]
    per_class.to_csv(output / "test_per_class_metrics.csv", index_label="variant")
    print("10 biến thể có F1 thấp nhất:\n", per_class.nsmallest(10, "f1-score").round(3))
    mistakes = np.flatnonzero(targets != predictions)
    print(f"Dự đoán sai {len(mistakes)}/{len(targets)} ảnh.")
    if len(mistakes):
        save_examples(dataset, mistakes[:8], output / "mistakes.png",
                      "Các ảnh dự đoán sai đầu tiên trên test", predictions)


# %% 11. Lưu mô hình đã chọn, tải lại và in top-5 của một ảnh
@torch.inference_mode()
def save_and_verify(model, winner, dataset, device, output):
    if len(dataset) == 0:
        raise ValueError("Dataset kiểm tra rỗng.")
    model.to(device, memory_format=torch.channels_last).eval()
    path = output / "efficientnet_b0_aircraft.pt"
    classes = dataset.classes
    prep = WEIGHTS.transforms()
    torch.save({
        "architecture": "efficientnet_b0", "classes": classes, "num_classes": len(classes),
        "strategy": str(winner["strategy"]), "epoch": int(winner["epoch"]),
        "val_loss": float(winner["val_loss"]),
        "preprocessing": {"footer_pixels": 20, "resize": prep.resize_size,
                          "crop": prep.crop_size, "interpolation": prep.interpolation.value,
                          "mean": prep.mean, "std": prep.std},
        "model_state": {k: v.cpu() for k, v in model.state_dict().items()},
    }, path)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    restored = build_model(saved["num_classes"], saved["strategy"], pretrained=False)
    restored.load_state_dict(saved["model_state"])
    restored.to(device, memory_format=torch.channels_last).eval()
    image, target = dataset[0]
    batch = _to_device(image.unsqueeze(0), device)
    logits = restored(batch)
    torch.testing.assert_close(logits, model(batch), atol=1e-5, rtol=1e-5)
    k = min(5, saved["num_classes"])
    probs, indices = logits.softmax(dim=1)[0].topk(k)
    print(f"\nĐã tải lại {path}, logits khớp. Nhãn thật: {classes[int(target)]}.")
    for i, p in zip(indices.tolist(), probs.tolist()):
        print(f"  {saved['classes'][i]}: {p:.2%}")


def _check(condition, message=""):
    if not condition:
        raise AssertionError(message)


def run_self_check():
    """Kiểm tra nhanh ngoại tuyến các hàm xử lý và vòng lặp huấn luyện."""
    set_seed()
    _check(crop_footer(Image.new("RGB", (64, 50))).size == (64, 30), "crop_footer >20 failed")
    _check(crop_footer(Image.new("RGB", (64, 20))).size == (64, 20), "crop_footer <=20 failed")

    num_classes, cpu = 3, torch.device("cpu")
    built = {s: build_model(num_classes, s, pretrained=False) for s in STRATEGIES}
    counts = {s: count_parameters(m) for s, m in built.items()}
    _check(0 < counts["Linear Probe"]["trainable"] < counts["Partial FT"]["trainable"]
           < counts["Full FT"]["trainable"] == counts["Scratch"]["trainable"]
           == counts["Full FT"]["total"], "parameter ordering failed")
    for fn in (lambda: build_model(num_classes, "unknown", pretrained=False),
               lambda: build_optimizer(built["Full FT"], "unknown")):
        try:
            fn()
            raise AssertionError("Expected ValueError for unknown strategy")
        except ValueError:
            pass
    probe_opt = build_optimizer(built["Linear Probe"], "Linear Probe")
    _check(sum(p.numel() for g in probe_opt.param_groups for p in g["params"]) == counts["Linear Probe"]["trainable"])
    full_groups = build_optimizer(built["Full FT"], "Full FT").param_groups
    group_ids = [id(p) for g in full_groups for p in g["params"]]
    _check(len(group_ids) == len(set(group_ids)) == len(list(built["Full FT"].parameters())))

    imgs = torch.randn(6, 3, 64, 64)
    labels = torch.tensor([0, 1, 2, 0, 1, 2])
    ds = TensorDataset(imgs, labels)
    ds.classes = [f"cls_{i}" for i in range(num_classes)]
    loader = DataLoader(ds, batch_size=3, shuffle=False)
    empty_loader = DataLoader(TensorDataset(imgs[:0], labels[:0]), batch_size=2)

    partial = built["Partial FT"].to(cpu, memory_format=torch.channels_last)
    bn_ref = next(m for m in partial.features[-2:].modules() if isinstance(m, nn.BatchNorm2d))
    bn_before = bn_ref.running_mean.clone()
    train_epoch(partial, loader, build_optimizer(partial, "Partial FT"),
                nn.CrossEntropyLoss(), cpu, "Partial FT", micro_batch_size=2, bf16=False)
    _check(all(
        not m.training
        for block in partial.features[:-2]
        for m in block.modules()
    ))
    _check(any(isinstance(m, nn.Conv2d) and m.training for m in partial.features[-2:].modules()))
    _check(partial.classifier[1].training)
    _check(all(not m.training for m in partial.modules() if isinstance(m, nn.BatchNorm2d)))
    _check(torch.equal(bn_before, bn_ref.running_mean))
    partial_hist, partial_sum = fit(
        partial, "Partial FT", loader, loader, epochs=1, device=cpu,
        num_classes=num_classes, micro_batch_size=2, bf16=False,
    )

    scratch = built["Scratch"].to(cpu, memory_format=torch.channels_last)
    scratch_5 = DataLoader(TensorDataset(torch.randn(5, 3, 32, 32), torch.tensor([0, 1, 2, 0, 1])),
                           batch_size=5, shuffle=False)
    scratch_loss = train_epoch(scratch, scratch_5, build_optimizer(scratch, "Scratch"),
                               nn.CrossEntropyLoss(), cpu, "Scratch", micro_batch_size=2, bf16=False)
    _check(np.isfinite(scratch_loss))

    probe = built["Linear Probe"]
    train_epoch(probe, loader, build_optimizer(probe, "Linear Probe"),
                nn.CrossEntropyLoss(), cpu, "Linear Probe", micro_batch_size=None, bf16=False)
    _check(not probe.features.training and all(
        not m.training for m in probe.modules() if isinstance(m, nn.BatchNorm2d)
    ))

    vecs = cache_features(probe, loader, cpu)
    _check(vecs.tensors[0].shape == (6, 1280) and not vecs.tensors[0].is_inference())
    vec_5 = DataLoader(TensorDataset(vecs.tensors[0][:5], vecs.tensors[1][:5]), batch_size=5, shuffle=False)
    head_full = copy.deepcopy(probe.classifier[1])
    head_micro = copy.deepcopy(probe.classifier[1])
    loss_full = train_epoch(head_full, vec_5, build_optimizer(head_full, "Linear Probe"),
                            nn.CrossEntropyLoss(), cpu, "Linear Probe", None, False)
    loss_micro = train_epoch(head_micro, vec_5, build_optimizer(head_micro, "Linear Probe"),
                             nn.CrossEntropyLoss(), cpu, "Linear Probe", 2, False)
    _check(abs(loss_full - loss_micro) < 1e-5)
    torch.testing.assert_close(head_full.weight, head_micro.weight, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(head_full.bias, head_micro.bias, atol=1e-5, rtol=1e-5)

    div_head = nn.Linear(3, num_classes)
    with torch.no_grad():
        div_head.weight.zero_()
        div_head.bias.zero_()
    x_diag = torch.eye(3) * 10.0
    tr_div = DataLoader(TensorDataset(x_diag, torch.tensor([0, 1, 2])), batch_size=3)
    va_div = DataLoader(TensorDataset(x_diag, torch.tensor([1, 2, 0])), batch_size=3)
    div_hist, div_sum = fit(div_head, "Linear Probe", tr_div, va_div, epochs=10,
                            device=cpu, num_classes=num_classes, micro_batch_size=None, bf16=False)
    _check(div_sum["epoch"] == 1 and len(div_hist) == 5 < 10)
    _check(div_hist[-1]["val_loss"] > div_sum["val_loss"] + 1e-3)
    restored_div, _, _ = evaluate(div_head, va_div, nn.CrossEntropyLoss(), cpu, num_classes)
    _check(abs(restored_div["loss"] - div_sum["val_loss"]) < 1e-5)

    for fn in (
        lambda: train_epoch(probe.classifier[1], loader, build_optimizer(probe.classifier[1], "Linear Probe"),
                            nn.CrossEntropyLoss(), cpu, "Linear Probe", 0, False),
        lambda: train_epoch(scratch, scratch_5, build_optimizer(scratch, "Scratch"),
                            nn.CrossEntropyLoss(), cpu, "Scratch", 1, False),
        lambda: train_epoch(probe.classifier[1], empty_loader, build_optimizer(probe.classifier[1], "Linear Probe"),
                            nn.CrossEntropyLoss(), cpu, "Linear Probe", None, False),
        lambda: evaluate(probe, empty_loader, nn.CrossEntropyLoss(), cpu, num_classes),
        lambda: evaluate(partial, loader, nn.CrossEntropyLoss(reduction="none"), cpu, num_classes),
    ):
        try:
            fn()
            raise AssertionError("Expected ValueError")
        except ValueError:
            pass

    eval_metrics, _, _ = evaluate(partial, loader, nn.CrossEntropyLoss(), cpu, num_classes)
    eval_sum, _, _ = evaluate(partial, loader, nn.CrossEntropyLoss(reduction="sum"), cpu, num_classes)
    _check(abs(eval_metrics["loss"] - eval_sum["loss"]) < 1e-5)
    _check(eval_metrics["top5"] == 1.0)
    vec_loader = DataLoader(vecs, batch_size=3, shuffle=False)
    probe_hist, probe_sum = fit(probe.classifier[1], "Linear Probe", vec_loader, vec_loader,
                                epochs=2, device=cpu, num_classes=num_classes,
                                micro_batch_size=None, bf16=False)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        winner = compare(pd.DataFrame(probe_hist + partial_hist), pd.DataFrame([probe_sum, partial_sum]), out)
        _check(winner["strategy"] in ("Linear Probe", "Partial FT"))
        report_test(partial, "Partial FT", loader, cpu, out)
        save_examples(ds, np.arange(len(ds)), out / "examples_plain.png", "Self-check")
        save_examples(ds, np.arange(len(ds)), out / "examples.png", "Self-check",
                      predictions=np.zeros(len(ds), dtype=int))
        save_and_verify(partial, partial_sum, ds, cpu, out)
        for fname in ("validation_comparison.csv", "history.csv", "learning_curves.png",
                      "final_test_metrics.csv", "confusion_matrix.png",
                      "test_per_class_metrics.csv", "examples_plain.png", "examples.png",
                      "efficientnet_b0_aircraft.pt"):
            _check((out / fname).is_file(), f"Thiếu file {fname}")
    print("Self-check passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5, help="Epoch cho Scratch/Partial/Full")
    parser.add_argument("--probe-epochs", type=int, default=25, help="Epoch cho Linear Probe")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--data-dir", type=Path, default=BASE_DIR / "data")
    parser.add_argument("--output-dir", type=Path, default=BASE_DIR / "buoi6_2_outputs")
    parser.add_argument("--micro-batch-size", type=int,
                        help="Chia nhỏ batch ảnh khi tính gradient để giảm VRAM (với Scratch/Full FT, thống kê BatchNorm tính theo từng micro-batch)")
    parser.add_argument("--bf16", action="store_true",
                        help="Dùng bfloat16 khi huấn luyện trên GPU có hỗ trợ")
    parser.add_argument("--self-check", action="store_true",
                        help="Chạy kiểm tra nhanh ngoại tuyến không cần tải dữ liệu/weights")
    args = parser.parse_args()
    if args.self_check:
        run_self_check()
        return
    if min(args.epochs, args.probe_epochs) < 1 or args.batch_size < 2:
        parser.error("Số epoch phải >= 1 và --batch-size phải >= 2.")
    if args.micro_batch_size is not None and not (2 <= args.micro_batch_size <= args.batch_size):
        parser.error("--micro-batch-size phải từ 2 đến --batch-size.")

    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.bf16 and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        parser.error("--bf16 cần GPU CUDA hỗ trợ bfloat16.")
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    train = make_loader(args.data_dir, "train", args.batch_size, device, download=True)
    clean_train = make_loader(args.data_dir, "train", args.batch_size, device, clean=True, download=False)
    val = make_loader(args.data_dir, "val", args.batch_size, device, download=False)
    classes = train.dataset.classes
    if len(classes) != 100 or classes != val.dataset.classes:
        raise ValueError("Danh sách lớp train/val không khớp 100 biến thể FGVC-Aircraft.")
    if not (len(train.dataset) == len(clean_train.dataset) == 3334 and len(val.dataset) == 3333):
        raise ValueError(
            f"Số ảnh train/val không đúng FGVC-Aircraft: {len(train.dataset)}/{len(val.dataset)}"
        )
    images, labels = next(iter(train))
    if images.shape[1:] != (3, 224, 224) or labels.shape != (len(images),):
        raise ValueError(f"Kích thước batch không hợp lệ: {tuple(images.shape)}, {tuple(labels.shape)}")
    print(f"Thiết bị {device} | seed {SEED} | {len(classes)} biến thể | "
          f"{len(train.dataset)} ảnh train | {len(val.dataset)} ảnh validation")
    print(f"Batch ảnh {args.batch_size} | micro-batch {args.micro_batch_size or args.batch_size}"
          f" | bfloat16 {args.bf16}")
    print("Kích thước batch ảnh và nhãn:", tuple(images.shape), tuple(labels.shape))
    indices = np.linspace(0, len(clean_train.dataset) - 1, 10, dtype=int)
    save_examples(clean_train.dataset, indices, output / "train_examples.png", "Ảnh mẫu từ train")

    histories, summaries, candidates = run_experiments(train, clean_train, val, args, device)
    winner = compare(histories, summaries, output)
    winner_strategy = winner["strategy"]
    model = candidates[winner_strategy].to(device, memory_format=torch.channels_last).eval()
    test = make_loader(args.data_dir, "test", args.batch_size, device, download=False)
    if len(test.dataset) != 3333 or classes != test.dataset.classes:
        raise ValueError("Tập test không khớp 3333 ảnh hoặc danh sách lớp.")
    report_test(model, winner_strategy, test, device, output)
    save_and_verify(model, winner, test.dataset, device, output)


if __name__ == "__main__":
    main()
