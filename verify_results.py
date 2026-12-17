"""独立核验划分、逐样本预测、汇总指标和报告文件，不重新训练模型。"""
from pathlib import Path
import base64
import csv
import gzip
import hashlib
import json
import re
import struct
from urllib.parse import unquote

import numpy as np


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
GROUPS = ("pretrained", "random")
CLASS_NAMES = ["上衣", "裤子", "套衫", "连衣裙", "外套", "凉鞋", "衬衫", "运动鞋", "包", "短靴"]
FIGURES = ("samples.png", "residual_block.png", "curves.png", "confusion.png", "errors.png", "comparison.png")


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def close(actual, expected, message, atol=1e-6, rtol=1e-6):
    require(np.allclose(actual, expected, atol=atol, rtol=rtol),
            f"{message}: 实际 {actual}，重算 {expected}")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def read_official_labels(training):
    """直接读取 torchvision 下载的 IDX 标签，避免用预测文件自证标签。"""
    filename = "train-labels-idx1-ubyte" if training else "t10k-labels-idx1-ubyte"
    path = ROOT / "data" / "FashionMNIST" / "raw" / filename
    if path.is_file():
        raw = path.read_bytes()
    else:
        compressed = path.with_name(path.name + ".gz")
        require(compressed.is_file(), f"缺少原始标签文件 {path}")
        with gzip.open(compressed, "rb") as file:
            raw = file.read()
    magic, count = struct.unpack(">II", raw[:8])
    require(magic == 2049 and len(raw) == count + 8, f"IDX 标签格式不正确: {path}")
    labels = np.frombuffer(raw, dtype=np.uint8, offset=8)
    require(count == (60000 if training else 10000), "原始数据集标签数量不正确")
    require(np.all((labels >= 0) & (labels < 10)), "原始标签超出 0 到 9")
    return labels


def verify_splits(summary):
    config = summary["config"]
    require(config["seed"] == 42 and config["epochs"] == 10, "实验种子或训练轮数与约定不符")
    require(config["batch_size"] == 16, "批量大小与约定不符")
    close(float(config["lr"]), 1e-4, "学习率", atol=0, rtol=0)
    require(config["input_size"] == [3, 224, 224], "输入尺寸不正确")
    require(config["train_all_parameters"] is True, "应当微调全部参数")
    official_train, official_test = read_official_labels(True), read_official_labels(False)
    with np.load(RESULTS / "split_indices.npz", allow_pickle=False) as archive:
        split = {key: archive[key].copy() for key in archive.files}
    expected_sizes = {"train": 600, "validation": 200, "test": 1000}
    for key, size in expected_sizes.items():
        require(config[key + "_samples"] == size, f"{key} 样本数与实验说明不符")
        ids = split[key]
        labels = official_test if key == "test" else official_train
        require(ids.dtype == np.int64 and ids.shape == (size,), f"{key} 索引形状或类型不正确")
        require(np.all((ids >= 0) & (ids < len(labels))), f"{key} 索引越界")
        require(np.array_equal(ids, np.unique(ids)), f"{key} 索引未排序或有重复")
        require(np.array_equal(split[key + "_labels"], labels[ids]), f"{key} 保存标签与原始 IDX 标签不符")
        require(np.array_equal(np.bincount(labels[ids], minlength=10), np.full(10, size // 10)),
                f"{key} 未按每类相同数量分层")
    require(not np.intersect1d(split["train"], split["validation"]).size, "训练与验证有样本重叠")
    split_hash = hashlib.sha256(split["train"].tobytes() + split["validation"].tobytes()
                                + split["test"].tobytes()).hexdigest()
    require(split_hash == summary["environment"]["split_sha256"], "划分哈希不一致")
    print("通过：600 / 200 / 1000 分层划分、训练验证不重叠、标签对应原始 IDX")
    return split


def verify_metrics(summary, split):
    history = read_csv(RESULTS / "history.csv")
    predictions = read_csv(RESULTS / "predictions.csv")
    classes = read_csv(RESULTS / "per_class.csv")
    require(len(history) == 20 and {row["group"] for row in history} == set(GROUPS), "训练记录应当包含两组各十轮")
    require(len(predictions) == 2000 and {row["group"] for row in predictions} == set(GROUPS), "逐样本预测数量不正确")
    require(len(classes) == 20 and {row["group"] for row in classes} == set(GROUPS), "分类别指标数量不正确")
    groups = {group["key"]: group for group in summary["groups"]}
    require(len(summary["groups"]) == 2 and set(groups) == set(GROUPS), "汇总分组不正确")
    for key in GROUPS:
        group = groups[key]
        require(group["pretrained"] is (key == "pretrained"), f"{key} 的预训练标记不正确")
        require(group["parameters"] == 11181642 and group["trainable_parameters"] == 11181642,
                f"{key} 参数量不正确或没有训练全部参数")
        require(np.isfinite(group["seconds"]) and group["seconds"] > 0, f"{key} 耗时不正确")
        rows = [row for row in history if row["group"] == key]
        require([int(row["epoch"]) for row in rows] == list(range(1, 11)), f"{key} 训练轮次不完整")
        for row in rows:
            for metric in ("train_loss", "val_loss", "train_accuracy", "val_accuracy"):
                value = float(row[metric])
                require(np.isfinite(value) and value >= 0, f"{key} {metric} 不是有效数值")
                if "accuracy" in metric:
                    require(value <= 1, f"{key} {metric} 超出范围")
            close(float(row["train_accuracy"]) * 600,
                  round(float(row["train_accuracy"]) * 600), f"{key} 训练准确率分母")
            close(float(row["val_accuracy"]) * 200,
                  round(float(row["val_accuracy"]) * 200), f"{key} 验证准确率分母")
        best = min(rows, key=lambda row: float(row["val_loss"]))
        require(group["best_epoch"] == int(best["epoch"]), f"{key} 最佳轮次不是验证损失最小值对应的首个轮次")
        close(group["best_val_loss"], float(best["val_loss"]), f"{key} 最佳验证损失", atol=1e-12)
        with np.load(RESULTS / f"logits_{key}.npz", allow_pickle=False) as archive:
            logits = archive["logits"].astype(np.float64)
            labels, indices = archive["labels"], archive["indices"]
        require(logits.shape == (1000, 10) and np.isfinite(logits).all(), f"{key} logits 形状或数值异常")
        require(np.array_equal(indices, split["test"]), f"{key} 测试顺序与固定索引不符")
        require(np.array_equal(labels, split["test_labels"]), f"{key} 测试标签与原始 IDX 不符")
        # float64 稳定重算交叉熵和概率，不依赖 PyTorch 评估函数。
        shifted = logits - logits.max(axis=1, keepdims=True)
        log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        probabilities = np.exp(log_probs)
        losses = -log_probs[np.arange(1000), labels]
        pred = logits.argmax(axis=1)
        matrix = np.bincount(labels * 10 + pred, minlength=100).reshape(10, 10)
        recorded_matrix = np.loadtxt(RESULTS / f"confusion_{key}.csv", delimiter=",", dtype=np.int64)
        require(np.array_equal(matrix, recorded_matrix), f"{key} 混淆矩阵与 logits 预测不符")
        require(np.array_equal(matrix.sum(axis=1), np.full(10, 100)), f"{key} 各类测试数量不正确")
        require(group["correct"] == int(matrix.trace()) and group["errors"] == 1000 - int(matrix.trace()),
                f"{key} 正确或错分数不符")
        close(group["accuracy"], np.mean(pred == labels), f"{key} 测试准确率", atol=1e-12)
        close(group["test_loss"], losses.mean(), f"{key} 测试交叉熵")
        rows = [row for row in predictions if row["group"] == key]
        require([int(row["index"]) for row in rows] == indices.tolist(), f"{key} CSV 测试索引不符")
        require([int(row["true"]) for row in rows] == labels.tolist(), f"{key} CSV 真实标签不符")
        require([int(row["pred"]) for row in rows] == pred.tolist(), f"{key} CSV 预测标签不符")
        close(np.array([float(row["loss"]) for row in rows]), losses, f"{key} CSV 逐样本交叉熵", atol=1e-5)
        close(np.array([[float(row[f"p{c}"]) for c in range(10)] for row in rows]), probabilities,
              f"{key} CSV 类别概率", atol=2e-7)
        close(np.array([float(row["confidence"]) for row in rows]), probabilities.max(axis=1),
              f"{key} CSV 置信度", atol=2e-7)
        class_rows = [row for row in classes if row["group"] == key]
        require([int(row["label"]) for row in class_rows] == list(range(10)), f"{key} 分类别记录不完整")
        f1_scores = []
        for c, row in enumerate(class_rows):
            tp, support, predicted = int(matrix[c, c]), int(matrix[c].sum()), int(matrix[:, c].sum())
            precision, recall = tp / predicted if predicted else 0.0, tp / support
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            require(row["name"] == CLASS_NAMES[c] and int(row["support"]) == support, f"{key} 类别名或支持数不符")
            for metric, expected in (("precision", precision), ("recall", recall), ("f1", f1)):
                close(float(row[metric]), expected, f"{key} 类别 {c} {metric}", atol=1e-12)
            f1_scores.append(f1)
        close(group["macro_f1"], np.mean(f1_scores), f"{key} macro_f1", atol=1e-12)
        print(f"通过：{key} 的验证选模、1000 张预测、交叉熵、混淆矩阵、准确率与各类指标")


def verify_artifacts(summary):
    stages = json.loads((RESULTS / "model_structure.json").read_text(encoding="utf-8"))
    expected = [("conv1", [1, 64, 112, 112]), ("maxpool", [1, 64, 56, 56]),
                ("layer1", [1, 64, 56, 56]), ("layer2", [1, 128, 28, 28]),
                ("layer3", [1, 256, 14, 14]), ("layer4", [1, 512, 7, 7]),
                ("avgpool", [1, 512, 1, 1]), ("fc", [1, 10])]
    require([(row["stage"], row["shape"]) for row in stages] == expected, "网络各阶段输出尺寸不正确")
    weights = ROOT / "data" / "torch_hub" / "checkpoints" / "resnet18-f37072fd.pth"
    if weights.is_file():
        require(hashlib.sha256(weights.read_bytes()).hexdigest() == summary["environment"]["weights_sha256"],
                "本地预训练权重哈希与记录不符")
    source = (ROOT / "resnet_experiment.py").read_text(encoding="utf-8")
    blocks = [block.split("\n", 1)[1] for block in source.split("# %% ")[1:]]
    notebook = json.loads((ROOT / "experiment7.ipynb").read_text(encoding="utf-8"))
    cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    require(len(cells) == len(blocks), "Notebook 代码单元数与源程序不符")
    execution_counts, embedded_images = [], []
    for i, (cell, code) in enumerate(zip(cells, blocks), 1):
        require("".join(cell["source"]).replace("\r\n", "\n").strip() == code.strip(),
                f"Notebook 第 {i} 个代码单元与程序不符")
        require(isinstance(cell.get("execution_count"), int) and cell["execution_count"] > 0,
                f"Notebook 第 {i} 个代码单元没有执行记录")
        execution_counts.append(cell["execution_count"])
        for output in cell.get("outputs", []):
            require(output["output_type"] != "error", f"Notebook 第 {i} 个代码单元存在错误输出")
            data = output.get("data", {})
            if "image/png" in data:
                encoded = data["image/png"]
                embedded_images.append(base64.b64decode("".join(encoded) if isinstance(encoded, list) else encoded))
    require(execution_counts == sorted(set(execution_counts)), "Notebook 执行顺序不连续或有重复")
    for name in FIGURES:
        path = RESULTS / "figures" / name
        require(path.is_file() and path.stat().st_size > 1000, f"缺少有效图片 {name}")
        require(path.read_bytes() in embedded_images, f"Notebook 未嵌入当前结果图 {name}")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for target in re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", readme):
        if target.startswith(("https://", "http://", "mailto:", "#")):
            continue
        filename = unquote(target.split("#", 1)[0].split("?", 1)[0]).strip("<>")
        # 本程序在全部核验通过后写出该记录，允许首次运行时尚未存在。
        if filename == "results/verification.json":
            continue
        require((ROOT / filename).is_file(), f"README 本地链接无效: {target}")
    print("通过：网络尺寸、Notebook 源码与运行输出、六张嵌入图片及 README 本地链接")


def main():
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    split = verify_splits(summary)
    verify_metrics(summary, split)
    verify_artifacts(summary)
    filenames = ["results/summary.json", "results/history.csv", "results/predictions.csv",
                 "results/per_class.csv", "results/split_indices.npz", "results/model_structure.json",
                 "experiment7.ipynb", "README.md", "resnet_experiment.py", "verify_results.py"]
    filenames += [f"results/{kind}_{key}.{extension}" for key in GROUPS
                  for kind, extension in (("logits", "npz"), ("confusion", "csv"))]
    filenames += ["results/figures/" + name for name in FIGURES]
    record = {"status": "passed", "checks": [
        "原始 IDX 标签与分层划分", "训练与验证无重叠", "验证损失选模",
        "从 logits 独立重算交叉熵与预测指标", "CSV、混淆矩阵与分类别指标",
        "模型尺寸", "Notebook 源码、运行输出与六张图片", "README 本地链接"],
        "sample_counts": {key: len(split[key]) for key in ("train", "validation", "test")},
        "groups": [{key: group[key] for key in ("key", "best_epoch", "accuracy", "test_loss", "macro_f1")}
                   for group in summary["groups"]],
        "sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in filenames}}
    (RESULTS / "verification.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print("全部核验通过，已写出 verification.json，未重新训练或改写数值结果。")


if __name__ == "__main__":
    main()
