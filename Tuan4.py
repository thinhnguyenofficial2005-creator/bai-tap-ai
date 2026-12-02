# -*- coding: utf-8 -*-
"""
HỌC PHẦN: TRÍ TUỆ NHÂN TẠO (AI) - BÀI TẬP TUẦN 4
MÔ HÌNH MULTI-LAYER PERCEPTRON (MLP) TRÊN DỮ LIỆU ẢNH FASHION-MNIST
================================================================================
Tệp tích hợp toàn bộ 6 bài thực hành mở rộng:
  - Bài 1: Khảo sát độ sâu kiến trúc mạng (1, 2, 3 hidden layers)
  - Bài 2: Khảo sát tốc độ học (Learning Rate: 1e-2, 1e-3, 1e-4)
  - Bài 3: Khảo sát kích thước lô dữ liệu (Batch Size: 32, 128, 512)
  - Bài 4: Khảo sát kỹ thuật điều chuẩn Dropout (Dropout 0.3)
  - Bài 5: Khảo sát kỹ thuật điều chuẩn L2 Regularization (Weight Decay)
  - Bài 6: Phân tích lỗi mô hình (Error Analysis - Top 20 mẫu sai tự tin nhất)

Cách dùng:
  python Tuan4.py --bai all          # Chạy tất cả 6 bài (mặc định, lưu ảnh)
  python Tuan4.py --bai 1            # Chỉ chạy Bài 1
  python Tuan4.py --bai 1 --show     # Chạy Bài 1 và bật cửa sổ xem trước biểu đồ
================================================================================
"""

import os
import re
import sys
import io
import math
import time
import argparse
import warnings
from collections import Counter

# Tắt toàn bộ cảnh báo của hệ điều hành, Python và thư viện
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"      # Ẩn INFO, WARNING, ERROR của TensorFlow C++
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"     # Tắt cảnh báo oneDNN
warnings.filterwarnings("ignore")            # Bỏ qua mọi Python Runtime/Deprecation Warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Chặn triệt để các thông điệp absl / cudart cấp C-level khi import TensorFlow
# Có cơ chế fallback an toàn cho môi trường không có fileno thật (Jupyter, Colab...)
_saved_stderr_fd = None
try:
    _stderr_fd = sys.stderr.fileno()
    _saved_stderr_fd = os.dup(_stderr_fd)
    _devnull_fd = os.open(os.devnull, os.O_WRONLY)
    os.dup2(_devnull_fd, _stderr_fd)
    os.close(_devnull_fd)
    import tensorflow as tf
except (AttributeError, OSError, io.UnsupportedOperation):
    import tensorflow as tf
finally:
    if _saved_stderr_fd is not None:
        os.dup2(_saved_stderr_fd, _stderr_fd)
        os.close(_saved_stderr_fd)

tf.get_logger().setLevel("ERROR")

# Cấu hình seed cố định đảm bảo khả năng tái lập
SEED = 42
tf.keras.utils.set_random_seed(SEED)

OUTPUT_DIR = "Ket_qua"
os.makedirs(OUTPUT_DIR, exist_ok=True)

CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]


# ==============================================================================
# HÀM DÙNG CHUNG: NẠP DỮ LIỆU & XÂY DỰNG MÔ HÌNH MLP
# ==============================================================================
def load_fashion_mnist():
    """Tải dữ liệu Fashion-MNIST, chia 50k train / 10k val / 10k test, chuẩn hóa [0, 1]."""
    print("\n--- Đang tải và chuẩn hóa bộ dữ liệu Fashion-MNIST ---")
    (X_train_full, y_train_full), (X_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
    val_size = 10_000
    X_train = X_train_full[:-val_size].astype("float32") / 255.0
    y_train = y_train_full[:-val_size]
    X_val = X_train_full[-val_size:].astype("float32") / 255.0
    y_val = y_train_full[-val_size:]
    X_test = X_test.astype("float32") / 255.0

    print(f"  + Training set   : {X_train.shape}, nhãn: {y_train.shape}")
    print(f"  + Validation set : {X_val.shape}, nhãn: {y_val.shape}")
    print(f"  + Test set       : {X_test.shape}, nhãn: {y_test.shape}")
    return X_train, y_train, X_val, y_val, X_test, y_test


def make_ds(X, y, batch_size=64, shuffle=False):
    """Tạo tf.data.Dataset tối ưu I/O pipeline."""
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(X), seed=SEED)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def build_mlp(hidden_units=(256, 128), dropout_rate=0.0, l2_val=0.0, name="MLP"):
    """
    Hàm khởi tạo mạng MLP tham số hóa dùng chung cho toàn bộ 6 bài.
    Hỗ trợ tùy biến: số tầng ẩn, hệ số Dropout, và hệ số phạt L2 Regularization.
    Tên mô hình được làm sạch loại bỏ mọi dấu chấm và ký tự đặc biệt theo chuẩn Keras 3.
    """
    reg = tf.keras.regularizers.l2(l2_val) if l2_val > 0 else None
    
    clean_name = "MLP"
    if name:
        clean_name = re.sub(r"[^A-Za-z0-9_-]", "_", str(name))
        if not clean_name or not clean_name[0].isalnum():
            clean_name = "m_" + clean_name

    model = tf.keras.Sequential(name=clean_name)
    model.add(tf.keras.layers.Input(shape=(28, 28)))
    model.add(tf.keras.layers.Flatten(name="flatten"))

    for i, units in enumerate(hidden_units, 1):
        model.add(tf.keras.layers.Dense(units, activation="relu", kernel_regularizer=reg, name=f"dense_{i}"))
        if dropout_rate > 0:
            model.add(tf.keras.layers.Dropout(dropout_rate, name=f"dropout_{i}"))

    model.add(tf.keras.layers.Dense(10, activation="softmax", name="output"))
    return model


def save_and_show(fig, filename, show=False):
    """
    Lưu biểu đồ chất lượng cao vào thư mục Ket_qua.
    Chỉ hiển thị pop-up khi có cờ --show và có màn hình GUI để tránh chặn tiến trình.
    """
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    print(f">> [Đã lưu biểu đồ]: {path}")
    if show and os.environ.get("DISPLAY"):
        plt.show()
    plt.close(fig)


# ==============================================================================
# BÀI 1: KHẢO SÁT ĐỘ SÂU KIẾN TRÚC MẠNG MLP (1, 2, 3 HIDDEN LAYERS)
# ==============================================================================
def run_bai1(data, show=False):
    print("\n" + "=" * 80)
    print("BÀI 1: KHẢO SÁT ĐỘ SÂU KIẾN TRÚC MẠNG (1, 2, 3 HIDDEN LAYERS)")
    print("=" * 80)
    X_train, y_train, X_val, y_val, X_test, y_test = data
    train_ds = make_ds(X_train, y_train, batch_size=64, shuffle=True)
    val_ds = make_ds(X_val, y_val, batch_size=64)
    test_ds = make_ds(X_test, y_test, batch_size=64)

    configs = [
        {"id": "Model_1_Hidden", "title": "1 Hidden Layer", "units": [256], "arch": "784 -> 256 -> 10"},
        {"id": "Model_2_Hidden", "title": "2 Hidden Layers (Baseline)", "units": [256, 128], "arch": "784 -> 256 -> 128 -> 10"},
        {"id": "Model_3_Hidden", "title": "3 Hidden Layers", "units": [256, 128, 64], "arch": "784 -> 256 -> 128 -> 64 -> 10"}
    ]

    results, histories = [], {}
    for cfg in configs:
        title = cfg["title"]
        print(f"\n--- Đang huấn luyện: {title} ({cfg['arch']}) ---")
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(SEED)

        model = build_mlp(hidden_units=cfg["units"], name=cfg["id"])
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
            loss=tf.keras.losses.SparseCategoricalCrossentropy(),
            metrics=["accuracy"]
        )

        es = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)
        t0 = time.perf_counter()
        hist = model.fit(train_ds, validation_data=val_ds, epochs=30, callbacks=[es], verbose=1)
        train_time = time.perf_counter() - t0

        val_loss, val_acc = model.evaluate(val_ds, verbose=0)
        test_loss, test_acc = model.evaluate(test_ds, verbose=0)
        histories[title] = hist.history

        results.append({
            "Kiến trúc": title,
            "Tầng ẩn": str(cfg["units"]),
            "Số Parameter": f"{model.count_params():,}",
            "Thời gian (s)": round(train_time, 2),
            "Epochs dừng": len(hist.history["loss"]),
            "Val Acc (%)": round(val_acc * 100, 2),
            "Test Acc (%)": round(test_acc * 100, 2)
        })

    df = pd.DataFrame(results)
    print("\n" + df.to_string(index=False))

    # Vẽ biểu đồ 4 tiêu chí
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    x_pos = np.arange(len(configs))
    colors = ["#4C72B0", "#55A868", "#C44E52"]

    # (a) Parameters
    raw_params = [int(r["Số Parameter"].replace(",", "")) for r in results]
    max_p = max(raw_params)
    axes[0, 0].bar(x_pos, raw_params, color=colors, width=0.5, edgecolor="black")
    axes[0, 0].set_xticks(x_pos)
    axes[0, 0].set_xticklabels([c["title"] for c in configs])
    axes[0, 0].set_ylim(0, max_p * 1.15)
    axes[0, 0].set_title("1. Số lượng tham số (Parameters)", fontweight="bold")
    for i, p in enumerate(raw_params):
        axes[0, 0].text(i, p + max_p * 0.02, f"{p:,}", ha="center", va="bottom", fontweight="bold")

    # (b) Thời gian
    times = [r["Thời gian (s)"] for r in results]
    max_t = max(times)
    axes[0, 1].bar(x_pos, times, color=colors, width=0.5, edgecolor="black")
    axes[0, 1].set_xticks(x_pos)
    axes[0, 1].set_xticklabels([c["title"] for c in configs])
    axes[0, 1].set_ylim(0, max_t * 1.2)
    axes[0, 1].set_title("2. Thời gian huấn luyện (giây)", fontweight="bold")
    for i, t in enumerate(times):
        axes[0, 1].text(i, t + max_t * 0.025, f"{t:.1f}s", ha="center", va="bottom", fontweight="bold")

    # (c) Accuracy với giới hạn động
    w = 0.35
    val_accs = [r["Val Acc (%)"] for r in results]
    test_accs = [r["Test Acc (%)"] for r in results]
    min_a = min(min(val_accs), min(test_accs))
    max_a = max(max(val_accs), max(test_accs))
    axes[1, 0].bar(x_pos - w/2, val_accs, width=w, label="Val Acc", color="#4C72B0", edgecolor="black")
    axes[1, 0].bar(x_pos + w/2, test_accs, width=w, label="Test Acc", color="#55A868", edgecolor="black")
    axes[1, 0].set_xticks(x_pos)
    axes[1, 0].set_xticklabels([c["title"] for c in configs])
    axes[1, 0].set_ylim(max(0.0, min_a - 2.0), min(100.0, max_a + 2.0))
    axes[1, 0].set_title("3. Độ chính xác (Validation vs Test)", fontweight="bold")
    axes[1, 0].legend()

    # (d) Loss curves bắt đầu từ Epoch 1
    for (name, h), col in zip(histories.items(), colors):
        epochs_r = range(1, len(h["val_loss"]) + 1)
        axes[1, 1].plot(epochs_r, h["val_loss"], label=f"Val Loss: {name}", color=col, linewidth=2)
    axes[1, 1].set_title("4. Diễn biến Validation Loss theo Epoch", fontweight="bold")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].legend()
    axes[1, 1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    save_and_show(fig, "so_sanh_kien_truc_mlp.png", show=show)


# ==============================================================================
# BÀI 2: KHẢO SÁT TỐC ĐỘ HỌC (LEARNING RATE: 1e-2, 1e-3, 1e-4)
# ==============================================================================
def run_bai2(data, show=False):
    print("\n" + "=" * 80)
    print("BÀI 2: KHẢO SÁT TỐC ĐỘ HỌC (LEARNING RATE: 1e-2, 1e-3, 1e-4)")
    print("=" * 80)
    X_train, y_train, X_val, y_val, X_test, y_test = data
    train_ds = make_ds(X_train, y_train, batch_size=64, shuffle=True)
    val_ds = make_ds(X_val, y_val, batch_size=64)
    test_ds = make_ds(X_test, y_test, batch_size=64)

    learning_rates = [1e-2, 1e-3, 1e-4]
    epochs = 20
    results, histories = [], {}

    for lr in learning_rates:
        lr_tag = f"{lr:.0e}"
        print(f"\n--- Đang huấn luyện với Learning Rate: {lr_tag} ({lr}) ---")
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(SEED)

        model = build_mlp(hidden_units=[256, 128])
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
            loss=tf.keras.losses.SparseCategoricalCrossentropy(),
            metrics=["accuracy"]
        )

        hist = model.fit(train_ds, validation_data=val_ds, epochs=epochs, verbose=1)
        histories[lr_tag] = hist.history

        val_loss, val_acc = model.evaluate(val_ds, verbose=0)
        test_loss, test_acc = model.evaluate(test_ds, verbose=0)

        results.append({
            "Learning Rate": lr_tag,
            "Train Loss": round(hist.history["loss"][-1], 4),
            "Val Loss": round(val_loss, 4),
            "Val Acc (%)": round(val_acc * 100, 2),
            "Test Acc (%)": round(test_acc * 100, 2)
        })

    df = pd.DataFrame(results)
    print("\n" + df.to_string(index=False))

    # Vẽ Learning Curves
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    epochs_range = range(1, epochs + 1)
    colors = {"1e-02": "#d62728", "1e-03": "#2ca02c", "1e-04": "#1f77b4"}

    for lr_tag, h in histories.items():
        c = colors[lr_tag]
        axes[0].plot(epochs_range, h["loss"], "--", color=c, alpha=0.7, label=f"Train (lr={lr_tag})")
        axes[0].plot(epochs_range, h["val_loss"], "-", color=c, linewidth=2, label=f"Val (lr={lr_tag})")

        axes[1].plot(epochs_range, h["accuracy"], "--", color=c, alpha=0.7, label=f"Train (lr={lr_tag})")
        axes[1].plot(epochs_range, h["val_accuracy"], "-", color=c, linewidth=2, label=f"Val (lr={lr_tag})")

    axes[0].set_title("Đường cong Loss theo Epoch", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.5)

    axes[1].set_title("Đường cong Accuracy theo Epoch", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    save_and_show(fig, "learning_rate_comparison.png", show=show)


# ==============================================================================
# BÀI 3: KHẢO SÁT KÍCH THƯỚC LÔ DỮ LIỆU (BATCH SIZE: 32, 128, 512)
# ==============================================================================
def run_bai3(data, show=False):
    print("\n" + "=" * 80)
    print("BÀI 3: KHẢO SÁT KÍCH THƯỚC LÔ DỮ LIỆU (BATCH SIZE: 32, 128, 512)")
    print("=" * 80)
    X_train, y_train, X_val, y_val, X_test, y_test = data

    batch_sizes = [32, 128, 512]
    epochs = 20
    results = []

    for bs in batch_sizes:
        # Số step thực tế khi drop_remainder=False là math.ceil(N / bs)
        total_steps = math.ceil(len(X_train) / bs)
        print(f"\n--- Đang huấn luyện với Batch Size = {bs} ({total_steps} steps/epoch) ---")
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(SEED)

        train_ds = make_ds(X_train, y_train, batch_size=bs, shuffle=True)
        val_ds = make_ds(X_val, y_val, batch_size=bs)
        test_ds = make_ds(X_test, y_test, batch_size=bs)

        model = build_mlp(hidden_units=[256, 128])
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
            loss=tf.keras.losses.SparseCategoricalCrossentropy(),
            metrics=["accuracy"]
        )

        t0 = time.perf_counter()
        model.fit(train_ds, validation_data=val_ds, epochs=epochs, verbose=1)
        train_time = time.perf_counter() - t0

        val_loss, val_acc = model.evaluate(val_ds, verbose=0)
        test_loss, test_acc = model.evaluate(test_ds, verbose=0)

        results.append({
            "Batch Size": bs,
            "Steps/Epoch": total_steps,
            "Tổng thời gian (s)": round(train_time, 2),
            "Thời gian/Epoch (s)": round(train_time / epochs, 2),
            "Val Acc (%)": round(val_acc * 100, 2),
            "Test Acc (%)": round(test_acc * 100, 2)
        })

    df = pd.DataFrame(results)
    print("\n" + df.to_string(index=False))

    # Vẽ biểu đồ tốc độ và độ chính xác
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    x_labels = [f"BS = {bs}" for bs in batch_sizes]
    x_pos = np.arange(len(x_labels))
    colors = ["#4C72B0", "#55A868", "#C44E52"]

    # (a) Tốc độ
    max_time = max(df["Tổng thời gian (s)"])
    axes[0].bar(x_pos, df["Tổng thời gian (s)"], color=colors, width=0.5, edgecolor="black")
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(x_labels)
    axes[0].set_ylim(0, max_time * 1.2)
    axes[0].set_title("1. So sánh tốc độ huấn luyện (Tổng thời gian)", fontweight="bold")
    for i, v in enumerate(df["Tổng thời gian (s)"]):
        axes[0].text(i, v + max_time * 0.02, f"{v:.1f}s\n({df['Thời gian/Epoch (s)'][i]:.2f}s/ep)", ha="center", va="bottom", fontweight="bold")

    # (b) Accuracy với giới hạn động
    w = 0.35
    min_a = min(df["Val Acc (%)"].min(), df["Test Acc (%)"].min())
    max_a = max(df["Val Acc (%)"].max(), df["Test Acc (%)"].max())
    axes[1].bar(x_pos - w/2, df["Val Acc (%)"], width=w, label="Val Acc", color="#4C72B0", edgecolor="black")
    axes[1].bar(x_pos + w/2, df["Test Acc (%)"], width=w, label="Test Acc", color="#55A868", edgecolor="black")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(x_labels)
    axes[1].set_ylim(max(0.0, min_a - 2.0), min(100.0, max_a + 2.0))
    axes[1].set_title("2. So sánh Validation vs Test Accuracy", fontweight="bold")
    axes[1].legend()

    plt.tight_layout()
    save_and_show(fig, "batch_size_comparison.png", show=show)


# ==============================================================================
# BÀI 4: KHẢO SÁT KỸ THUẬT ĐIỀU CHUẨN DROPOUT (DROPOUT 0.3)
# ==============================================================================
def run_bai4(data, show=False):
    print("\n" + "=" * 80)
    print("BÀI 4: KHẢO SÁT KỸ THUẬT ĐIỀU CHUẨN DROPOUT (DROPOUT 0.3)")
    print("=" * 80)
    X_train, y_train, X_val, y_val, X_test, y_test = data
    train_ds = make_ds(X_train, y_train, batch_size=64, shuffle=True)
    val_ds = make_ds(X_val, y_val, batch_size=64)
    test_ds = make_ds(X_test, y_test, batch_size=64)

    configs = [
        ("Không Dropout (Baseline)", "Model_No_Dropout", 0.0),
        ("Có Dropout (0.3)", "Model_Dropout_03", 0.3)
    ]
    epochs = 25
    results, histories = [], {}

    for name, model_id, rate in configs:
        print(f"\n--- Đang huấn luyện: {name} ---")
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(SEED)

        model = build_mlp(hidden_units=[256, 128], dropout_rate=rate, name=model_id)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
            loss=tf.keras.losses.SparseCategoricalCrossentropy(),
            metrics=["accuracy"]
        )

        hist = model.fit(train_ds, validation_data=val_ds, epochs=epochs, verbose=1)
        histories[name] = hist.history

        final_train_acc = hist.history["accuracy"][-1] * 100
        final_val_acc = hist.history["val_accuracy"][-1] * 100
        gap = final_train_acc - final_val_acc
        _, test_acc = model.evaluate(test_ds, verbose=0)

        results.append({
            "Mô hình": name,
            "Train Acc Cuối (%)": round(final_train_acc, 2),
            "Val Acc Cuối (%)": round(final_val_acc, 2),
            "Khoảng cách Gap (%)": round(gap, 2),
            "Test Acc (%)": round(test_acc * 100, 2)
        })

    df = pd.DataFrame(results)
    print("\n" + df.to_string(index=False))

    # Tính toán giới hạn y động cho cả 2 biểu đồ
    all_acc = []
    for h in histories.values():
        all_acc.extend(h["accuracy"])
        all_acc.extend(h["val_accuracy"])
    ylim_low = max(0.0, min(all_acc) - 0.03)
    ylim_high = min(1.0, max(all_acc) + 0.02)

    # Vẽ biểu đồ Gap
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    epochs_range = range(1, epochs + 1)

    # (a) Baseline
    h_base = histories["Không Dropout (Baseline)"]
    axes[0].plot(epochs_range, h_base["accuracy"], "b-", linewidth=2, label="Train Acc")
    axes[0].plot(epochs_range, h_base["val_accuracy"], "r--", linewidth=2, label="Val Acc")
    axes[0].fill_between(epochs_range, h_base["accuracy"], h_base["val_accuracy"], color="gray", alpha=0.2, label="Overfitting Gap")
    axes[0].set_title("1. Không Dropout (Baseline) - Overfitting Rõ Rệt", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylim(ylim_low, ylim_high)
    axes[0].legend(loc="lower right")
    axes[0].grid(True, linestyle="--", alpha=0.5)

    # (b) Dropout 0.3
    h_drop = histories["Có Dropout (0.3)"]
    axes[1].plot(epochs_range, h_drop["accuracy"], "b-", linewidth=2, label="Train Acc")
    axes[1].plot(epochs_range, h_drop["val_accuracy"], "g--", linewidth=2, label="Val Acc")
    axes[1].fill_between(epochs_range, h_drop["accuracy"], h_drop["val_accuracy"], color="gray", alpha=0.2, label="Thu Hẹp Gap")
    axes[1].set_title("2. Có Dropout(0.3) - Thu Hẹp Khoảng Cách Train/Val", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(ylim_low, ylim_high)
    axes[1].legend(loc="lower right")
    axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    save_and_show(fig, "dropout_comparison.png", show=show)


# ==============================================================================
# BÀI 5: KHẢO SÁT KỸ THUẬT ĐIỀU CHUẨN L2 REGULARIZATION (WEIGHT DECAY)
# ==============================================================================
def run_bai5(data, show=False):
    print("\n" + "=" * 80)
    print("BÀI 5: KHẢO SÁT KỸ THUẬT ĐIỀU CHUẨN L2 REGULARIZATION (WEIGHT DECAY)")
    print("=" * 80)
    X_train, y_train, X_val, y_val, X_test, y_test = data
    train_ds = make_ds(X_train, y_train, batch_size=64, shuffle=True)
    val_ds = make_ds(X_val, y_val, batch_size=64)
    test_ds = make_ds(X_test, y_test, batch_size=64)

    l2_configs = [
        {"label": "Không L2 (Baseline)", "l2": 0.0},
        {"label": "L2 = 1e-4", "l2": 1e-4},
        {"label": "L2 = 1e-3", "l2": 1e-3}
    ]
    epochs = 25
    results, histories = [], {}

    for cfg in l2_configs:
        label = cfg["label"]
        l2_val = cfg["l2"]
        print(f"\n--- Đang huấn luyện: {label} (lambda = {l2_val}) ---")
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(SEED)

        model_name = f"MLP_l2_{str(l2_val).replace('.', '_')}"
        model = build_mlp(hidden_units=[256, 128], l2_val=l2_val, name=model_name)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
            loss=tf.keras.losses.SparseCategoricalCrossentropy(),
            metrics=["accuracy", tf.keras.metrics.SparseCategoricalCrossentropy(name="ce_loss")]
        )

        hist = model.fit(train_ds, validation_data=val_ds, epochs=epochs, verbose=1)
        histories[label] = hist.history

        # Tính chuẩn L2 của toàn bộ ma trận trọng số kernel
        weights = [w.numpy() for w in model.trainable_weights if "kernel" in w.name]
        weight_l2_norm = np.sqrt(sum(np.sum(w ** 2) for w in weights))

        val_loss, val_acc, val_ce = model.evaluate(val_ds, verbose=0)
        test_loss, test_acc, test_ce = model.evaluate(test_ds, verbose=0)

        results.append({
            "Mô hình": label,
            "L2 Lambda": l2_val,
            "Chuẩn Trọng số (L2 Norm)": round(float(weight_l2_norm), 2),
            "Train Acc (%)": round(hist.history["accuracy"][-1] * 100, 2),
            "Val Acc (%)": round(val_acc * 100, 2),
            "Test Acc (%)": round(test_acc * 100, 2)
        })

    df = pd.DataFrame(results)
    print("\n" + df.to_string(index=False))

    # Vẽ biểu đồ Validation Loss và Trọng số co cụm
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    epochs_range = range(1, epochs + 1)
    colors = ["#4C72B0", "#55A868", "#C44E52"]

    # (a) Validation loss (chú thích rõ đã tính thành phần phạt L2)
    for (name, h), col in zip(histories.items(), colors):
        axes[0].plot(epochs_range, h["val_loss"], linewidth=2, label=name, color=col)
    axes[0].set_title("1. Diễn biến Validation Loss theo Epoch\n(Bao gồm số hạng phạt L2)", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.5)

    # (b) Chuẩn trọng số
    x_pos = np.arange(len(df["Mô hình"]))
    max_norm = max(df["Chuẩn Trọng số (L2 Norm)"])
    bars = axes[1].bar(x_pos, df["Chuẩn Trọng số (L2 Norm)"], color=colors, width=0.5, edgecolor="black")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(df["Mô hình"])
    axes[1].set_ylim(0, max_norm * 1.2)
    axes[1].set_title("2. Tác động của L2: Co cụm độ lớn trọng số", fontweight="bold")
    for bar in bars:
        y = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2.0, y + max_norm * 0.02, f"{y:.1f}", ha="center", va="bottom", fontweight="bold")

    plt.tight_layout()
    save_and_show(fig, "l2_regularization_comparison.png", show=show)


# ==============================================================================
# BÀI 6: PHÂN TÍCH LỖI MÔ HÌNH (ERROR ANALYSIS - TOP 20 MẪU SAI TỰ TIN NHẤT)
# ==============================================================================
def run_bai6(data, show=False):
    print("\n" + "=" * 80)
    print("BÀI 6: PHÂN TÍCH LỖI MÔ HÌNH (ERROR ANALYSIS - TOP 20 MẪU SAI TỰ TIN NHẤT)")
    print("=" * 80)
    X_train, y_train, X_val, y_val, X_test, y_test = data
    train_ds = make_ds(X_train, y_train, batch_size=64, shuffle=True)
    val_ds = make_ds(X_val, y_val, batch_size=64)

    print("--- Đang huấn luyện mô hình Baseline với EarlyStopping ---")
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)

    model = build_mlp(hidden_units=[256, 128])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"]
    )
    es = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)
    model.fit(train_ds, validation_data=val_ds, epochs=25, callbacks=[es], verbose=1)

    print("\n--- Đang thực hiện inference trên Test Set (10,000 ảnh) ---")
    y_prob = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_prob, axis=1)

    wrong_mask = (y_pred != y_test)
    wrong_indices = np.where(wrong_mask)[0]
    total_wrong = len(wrong_indices)
    print(f"Tổng số mẫu sai: {total_wrong}/10,000 (Test Acc = {(1 - total_wrong/len(y_test))*100:.2f}%)")

    wrong_confidences = y_prob[wrong_indices, y_pred[wrong_indices]]
    top_20_order = np.argsort(wrong_confidences)[::-1][:20]
    top_20_indices = wrong_indices[top_20_order]

    records = []
    for rank, idx in enumerate(top_20_indices, 1):
        true_cls = CLASS_NAMES[y_test[idx]]
        pred_cls = CLASS_NAMES[y_pred[idx]]
        conf = y_prob[idx, y_pred[idx]] * 100
        records.append({
            "Top": rank,
            "Index": idx,
            "Lớp Thật (True)": true_cls,
            "Dự Đoán (Pred)": pred_cls,
            "Confidence (%)": round(conf, 2)
        })

    df_errors = pd.DataFrame(records)
    print("\n" + df_errors.to_string(index=False))

    pairs = [f"{r['Lớp Thật (True)']} -> {r['Dự Đoán (Pred)']}" for r in records]
    print("\nTop cặp nhầm lẫn phổ biến nhất:")
    for p, c in Counter(pairs).most_common(5):
        print(f"  • {p}: {c} mẫu")

    # Vẽ lưới 4x5 trực quan hóa lỗi sai
    fig, axes = plt.subplots(4, 5, figsize=(15, 9.5))
    fig.suptitle("TOP 20 MẪU DỰ ĐOÁN SAI VỚI CONFIDENCE CAO NHẤT (ERROR ANALYSIS)", fontsize=13, fontweight="bold", y=0.98)

    for i, (idx, ax) in enumerate(zip(top_20_indices, axes.ravel()), 1):
        true_cls = CLASS_NAMES[y_test[idx]]
        pred_cls = CLASS_NAMES[y_pred[idx]]
        conf = y_prob[idx, y_pred[idx]] * 100

        ax.imshow(X_test[idx], cmap="gray", aspect="equal")
        ax.set_title(
            f"#{i} | True: {true_cls}\nPred: {pred_cls} ({conf:.1f}%)",
            fontsize=9.5,
            color="#8B0000",
            fontweight="bold",
            pad=4
        )
        ax.axis("off")

    plt.tight_layout(rect=[0, 0.02, 1, 0.95])
    save_and_show(fig, "top_20_high_confidence_errors.png", show=show)


# ==============================================================================
# ĐIỂM VÀO CHÍNH (ENTRY POINT) VÀ QUẢN LÝ THỰC THI
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Chương trình tích hợp 6 bài thực hành MLP trên Fashion-MNIST (Tuần 4)"
    )
    parser.add_argument(
        "--bai",
        type=str,
        default="all",
        choices=["1", "2", "3", "4", "5", "6", "all"],
        help="Chọn bài tập muốn chạy (1, 2, 3, 4, 5, 6 hoặc 'all' để chạy toàn bộ)."
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Hiển thị cửa sổ pop-up biểu đồ tương tác (mặc định chỉ lưu file ảnh để tránh dừng tiến trình)."
    )
    args = parser.parse_args()

    # Nạp dữ liệu 1 lần duy nhất cho toàn bộ các bài
    data = load_fashion_mnist()

    tasks = {
        "1": run_bai1,
        "2": run_bai2,
        "3": run_bai3,
        "4": run_bai4,
        "5": run_bai5,
        "6": run_bai6
    }

    if args.bai == "all":
        print("\n>>> BẮT ĐẦU CHẠY TOÀN BỘ 6 BÀI TẬP THỰC HÀNH <<<")
        for num in ["1", "2", "3", "4", "5", "6"]:
            tasks[num](data, show=args.show)
        print("\n>>> HOÀN THÀNH TOÀN BỘ 6 BÀI TẬP THỰC HÀNH! <<<")
    else:
        tasks[args.bai](data, show=args.show)


if __name__ == "__main__":
    main()
