"""从已保存的实验记录绘制报告图片。"""
from pathlib import Path
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle
import numpy as np
from torchvision.datasets import FashionMNIST


ROOT = Path(__file__).resolve().parent
CLASS_NAMES = ["上衣", "裤子", "套衫", "连衣裙", "外套", "凉鞋", "衬衫", "运动鞋", "包", "短靴"]
GROUP_KEYS = ["pretrained", "random"]
COLORS = {"pretrained": "#276A98", "random": "#C87532"}


def _read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def _save(fig, directory, filename):
    fig.savefig(directory / filename, dpi=150, facecolor="white")
    plt.close(fig)


def _confusion(rows):
    labels = np.array([int(row["true"]) for row in rows])
    preds = np.array([int(row["pred"]) for row in rows])
    return np.bincount(labels * 10 + preds, minlength=100).reshape(10, 10)


def _residual_block(directory):
    fig, ax = plt.subplots(figsize=(11.5, 3.9), layout="constrained")
    ax.set(xlim=(-0.2, 13.7), ylim=(0.15, 4.25))
    ax.axis("off")
    ax.set_title("ResNet-18 的基本残差块", fontsize=15, pad=14)

    def box(x, y, label, width=1.12, face="#E8F1F7"):
        patch = FancyBboxPatch((x - width / 2, y - 0.34), width, 0.68,
                               boxstyle="round,pad=0.035,rounding_size=0.08",
                               facecolor=face, edgecolor="#42647E", linewidth=1.2)
        ax.add_patch(patch)
        ax.text(x, y, label, ha="center", va="center", fontsize=10)

    def arrow(start, end):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>",
                                     mutation_scale=11, color="#344B5C", linewidth=1.35))

    y = 1.65
    positions = [0.55, 2.05, 3.55, 5.05, 6.55, 8.05]
    labels = ["输入 x", "3×3 卷积", "批归一化", "ReLU", "3×3 卷积", "批归一化"]
    for x, label in zip(positions, labels):
        box(x, y, label, width=1.05 if x == positions[0] else 1.12)
    for left, right in zip(positions, positions[1:]):
        arrow((left + 0.59, y), (right - 0.61, y))
    ax.text(5.0, 0.84, "残差分支：学习输入需要补充的变化", fontsize=11,
            ha="center", va="center", color="#42647E")

    add_x = 9.55
    ax.add_patch(Circle((add_x, y), radius=0.27, facecolor="#F8E7D6",
                        edgecolor="#A6632F", linewidth=1.3))
    ax.text(add_x, y, "+", ha="center", va="center", fontsize=19, color="#8B4E20")
    arrow((8.65, y), (add_x - 0.3, y))
    box(11.05, y, "ReLU")
    box(12.85, y, "输出", face="#E3F0E9")
    arrow((add_x + 0.3, y), (10.44, y))
    arrow((11.66, y), (12.25, y))
    ax.text(add_x, 0.83, "逐元素相加", ha="center", va="center", fontsize=10, color="#8B4E20")

    # 从输入处分出捷径；竖直路径与残差分支只在加法节点汇合。
    ax.plot([0.55, 0.55, add_x], [2.02, 3.0, 3.0], color="#344B5C", linewidth=1.35)
    arrow((add_x, 3.0), (add_x, y + 0.3))
    ax.text(5.05, 3.42, "捷径分支", ha="center", va="center", fontsize=11,
            color="#344B5C", fontweight="bold")
    ax.text(5.05, 2.65, "尺寸一致时直接传递；尺寸变化时使用 1×1 卷积与批归一化",
            ha="center", va="center", fontsize=10, color="#344B5C")
    _save(fig, directory, "residual_block.png")


def make_figures():
    results = ROOT / "results"
    output = results / "figures"
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
                         "axes.unicode_minus": False, "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    history = _read_csv(results / "history.csv")
    predictions = _read_csv(results / "predictions.csv")
    summary = json.loads((results / "summary.json").read_text(encoding="utf-8"))
    groups = {item["key"]: item for item in summary["groups"]}
    group_predictions = {key: [row for row in predictions if row["group"] == key]
                         for key in GROUP_KEYS}
    matrices = {key: _confusion(group_predictions[key]) for key in GROUP_KEYS}
    with np.load(results / "split_indices.npz") as splits:
        train_indices = splits["train"].copy()
    train_data = FashionMNIST(str(ROOT / "data"), train=True, download=False)
    test_data = FashionMNIST(str(ROOT / "data"), train=False, download=False)

    fig, axes = plt.subplots(2, 5, figsize=(9, 4.5), layout="constrained")
    train_labels = train_data.targets.numpy()[train_indices]
    for label, ax in enumerate(axes.flat):
        sample = int(train_indices[np.flatnonzero(train_labels == label)[0]])
        ax.imshow(train_data.data[sample].numpy(), cmap="gray", vmin=0, vmax=255,
                  interpolation="nearest")
        ax.set_title(CLASS_NAMES[label], fontsize=11)
        ax.axis("off")
    fig.suptitle("本次训练集中的十类服饰样本", fontsize=15)
    _save(fig, output, "samples.png")
    _residual_block(output)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), layout="constrained")
    for key in GROUP_KEYS:
        rows = [row for row in history if row["group"] == key]
        epochs = [int(row["epoch"]) for row in rows]
        axes[0].plot(epochs, [float(row["train_loss"]) for row in rows],
                     linestyle="--", color=COLORS[key], linewidth=1.6,
                     label=groups[key]["name"] + " 训练")
        axes[0].plot(epochs, [float(row["val_loss"]) for row in rows], marker="o",
                     color=COLORS[key], linewidth=1.8, markersize=4,
                     label=groups[key]["name"] + " 验证")
        axes[1].plot(epochs, [100 * float(row["val_accuracy"]) for row in rows],
                     marker="o", color=COLORS[key], linewidth=1.8, markersize=4,
                     label=groups[key]["name"])
    axes[0].set(xlabel="训练轮数", ylabel="平均交叉熵损失", title="训练与验证损失", ylim=(0, None))
    axes[1].set(xlabel="训练轮数", ylabel="验证准确率 / %", title="验证准确率", ylim=(0, 100))
    all_epochs = sorted({int(row["epoch"]) for row in history})
    for ax in axes:
        ax.set_xticks(all_epochs)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8, frameon=False)
    _save(fig, output, "curves.png")

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.9), layout="constrained")
    vmax = max(int(matrix.max()) for matrix in matrices.values())
    for ax, key in zip(axes, GROUP_KEYS):
        matrix = matrices[key]
        image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=vmax)
        for actual in range(10):
            for predicted in range(10):
                count = int(matrix[actual, predicted])
                if count or actual == predicted:
                    ax.text(predicted, actual, str(count), ha="center", va="center", fontsize=8,
                            color="white" if count > vmax * 0.55 else "#233B4D")
        ax.set(xticks=range(10), yticks=range(10), xlabel="预测类别", ylabel="真实类别",
               title=f"{groups[key]['name']}  准确率 {groups[key]['accuracy']:.2%}")
        ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right", fontsize=9)
        ax.set_yticklabels(CLASS_NAMES, fontsize=9)
    fig.colorbar(image, ax=axes, shrink=0.73, label="样本数")
    _save(fig, output, "confusion.png")

    wrong = [row for row in group_predictions["pretrained"] if row["true"] != row["pred"]]
    fig, axes = plt.subplots(2, 5, figsize=(11.2, 5.8), layout="constrained")
    for ax, row in zip(axes.flat, wrong[:10]):
        index, actual, predicted = int(row["index"]), int(row["true"]), int(row["pred"])
        ax.imshow(test_data.data[index].numpy(), cmap="gray", vmin=0, vmax=255,
                  interpolation="nearest")
        ax.set_title(f"原始序号 {index}  真实 {CLASS_NAMES[actual]}\n"
                     f"预测 {CLASS_NAMES[predicted]}  置信度 {float(row['confidence']):.0%}",
                     fontsize=9)
        ax.axis("off")
    for ax in axes.flat[min(10, len(wrong)):]:
        ax.axis("off")
    if not wrong:
        fig.text(0.5, 0.5, "本次测试没有错分图像", ha="center", fontsize=14)
    fig.suptitle("预训练组按测试顺序出现的前十张错分图像", fontsize=14)
    _save(fig, output, "errors.png")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), layout="constrained")
    values = [100 * groups[key]["accuracy"] for key in GROUP_KEYS]
    bars = axes[0].bar(range(2), values, width=0.52,
                       color=[COLORS[key] for key in GROUP_KEYS])
    axes[0].set(xticks=range(2), ylim=(0, 100), ylabel="测试准确率 / %", title="最终测试结果")
    axes[0].set_xticklabels([groups[key]["name"] for key in GROUP_KEYS])
    for bar, value in zip(bars, values):
        axes[0].text(bar.get_x() + bar.get_width() / 2, min(value + 2, 96),
                     f"{value:.2f}%", ha="center", va="bottom", fontsize=11)
    for key in GROUP_KEYS:
        matrix = matrices[key]
        recall = np.divide(np.diag(matrix), matrix.sum(axis=1),
                           out=np.zeros(10, dtype=float), where=matrix.sum(axis=1) != 0)
        axes[1].plot(range(10), recall * 100, marker="o", color=COLORS[key],
                     linewidth=1.7, markersize=4, label=groups[key]["name"])
    axes[1].set(xticks=range(10), ylim=(0, 100), ylabel="类别召回率 / %", title="各类服饰的识别情况")
    axes[1].set_xticklabels(CLASS_NAMES, rotation=45, ha="right", fontsize=9)
    axes[1].legend(fontsize=9, frameon=False)
    for ax in axes:
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    _save(fig, output, "comparison.png")
    print("已生成 samples、residual_block、curves、confusion、errors、comparison 共六张结果图")


if __name__ == "__main__":
    make_figures()
