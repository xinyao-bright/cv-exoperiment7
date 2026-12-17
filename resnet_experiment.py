# %% 环境与实验设置
from pathlib import Path
import csv
import hashlib
import json
import platform
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
import torchvision
from torchvision import datasets, models, transforms

ROOT = Path.cwd()
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
(ROOT / "checkpoints").mkdir(exist_ok=True)
torch.hub.set_dir(str(ROOT / "data" / "torch_hub"))
torch.set_num_threads(4)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
seed, batch_size, epochs, lr = 42, 16, 10, 1e-4
names = ["上衣", "裤子", "套衫", "连衣裙", "外套", "凉鞋", "衬衫", "运动鞋", "包", "短靴"]
config = {"seed": seed, "batch_size": batch_size, "epochs": epochs, "lr": lr,
          "train_samples": 600, "validation_samples": 200, "test_samples": 1000,
          "optimizer": "Adam", "selection": "验证集交叉熵最小的轮次",
          "input_size": [3, 224, 224], "train_all_parameters": True,
          "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}
print(f"Python {platform.python_version()} | PyTorch {torch.__version__} | torchvision {torchvision.__version__}")
print(f"设备 {device} | 批量 {batch_size} | 轮数 {epochs} | 两组学习率 {lr}")

# %% 数据读取与固定划分
transform = transforms.Compose([
    transforms.Resize(224),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(config["mean"], config["std"]),
])
train_full = datasets.FashionMNIST(ROOT / "data", train=True, download=True, transform=transform)
test_full = datasets.FashionMNIST(ROOT / "data", train=False, download=True, transform=transform)
rng = np.random.default_rng(seed)
train_ids, val_ids, test_ids = [], [], []
for label in range(10):
    ids = rng.permutation(np.flatnonzero(train_full.targets.numpy() == label))
    train_ids.extend(ids[:60])
    val_ids.extend(ids[60:80])
    test_ids.extend(rng.permutation(np.flatnonzero(test_full.targets.numpy() == label))[:100])
train_ids, val_ids, test_ids = [np.sort(np.array(ids, dtype=np.int64)) for ids in (train_ids, val_ids, test_ids)]
assert not np.intersect1d(train_ids, val_ids).size
np.savez_compressed(OUT / "split_indices.npz", train=train_ids, validation=val_ids, test=test_ids,
                    train_labels=train_full.targets.numpy()[train_ids],
                    validation_labels=train_full.targets.numpy()[val_ids],
                    test_labels=test_full.targets.numpy()[test_ids])
split_hash = hashlib.sha256(train_ids.tobytes() + val_ids.tobytes() + test_ids.tobytes()).hexdigest()
val_loader = DataLoader(Subset(train_full, val_ids.tolist()), batch_size=batch_size, shuffle=False)
test_loader = DataLoader(Subset(test_full, test_ids.tolist()), batch_size=batch_size, shuffle=False)
print("训练 / 验证 / 测试:", len(train_ids), len(val_ids), len(test_ids))
print("每类样本数: 60 / 20 / 100")
print("划分 SHA256:", split_hash)

# %% ResNet18 与评估函数
def reset_seed():
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def build_model(pretrained):
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    # 统一新分类头的初始化，区别主要来自主干及其预训练统计
    torch.manual_seed(seed + 1)
    model.fc = nn.Linear(model.fc.in_features, 10)
    return model.to(device)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    loss_sum, correct, count = 0.0, 0, 0
    all_logits, all_labels = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss_sum += F.cross_entropy(logits, y, reduction="sum").item()
        correct += (logits.argmax(1) == y).sum().item()
        count += len(y)
        all_logits.append(logits.cpu())
        all_labels.append(y.cpu())
    return loss_sum / count, correct / count, torch.cat(all_logits), torch.cat(all_labels)


def save_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


reset_seed()
probe = models.resnet18(weights=None)
probe.fc = nn.Linear(512, 10)
probe.eval()
structure, handles = [], []
for stage in ["conv1", "maxpool", "layer1", "layer2", "layer3", "layer4", "avgpool", "fc"]:
    def hook(module, inputs, output, stage=stage):
        structure.append({"stage": stage, "shape": list(output.shape)})
    handles.append(getattr(probe, stage).register_forward_hook(hook))
with torch.no_grad():
    probe(torch.zeros(1, 3, 224, 224))
for handle in handles:
    handle.remove()
parameters = sum(p.numel() for p in probe.parameters())
print("总参数量:", parameters)
print("残差块数量:", sum(isinstance(m, models.resnet.BasicBlock) for m in probe.modules()))
for row in structure:
    print(row["stage"], row["shape"])
(OUT / "model_structure.json").write_text(json.dumps(structure, indent=2), encoding="utf-8")
del probe

# %% 两组训练与独立测试
history, summaries, predictions, class_metrics = [], [], [], []
for key, name, pretrained in [("pretrained", "预训练微调", True), ("random", "随机初始化", False)]:
    reset_seed()
    model = build_model(pretrained)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(Subset(train_full, train_ids.tolist()), batch_size=batch_size,
                        shuffle=True, generator=generator)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_loss, best_epoch, best_state = float("inf"), 0, None
    start = time.perf_counter()
    print(f"\n{name}", flush=True)
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum, correct = 0.0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
        val_loss, val_acc, _, _ = evaluate(model, val_loader)
        record = {"group": key, "epoch": epoch, "train_loss": loss_sum / len(train_ids),
                  "train_accuracy": correct / len(train_ids),
                  "val_loss": val_loss, "val_accuracy": val_acc}
        history.append(record)
        save_rows(OUT / "history.csv", history)
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(best_state, ROOT / "checkpoints" / f"{key}_best.pt")
        print(f"第 {epoch:02d} 轮 | 训练损失 {record['train_loss']:.4f} | 验证损失 {val_loss:.4f} | 验证准确率 {val_acc:.2%}", flush=True)
    model.load_state_dict(best_state)
    test_loss, accuracy, logits, labels = evaluate(model, test_loader)
    seconds = time.perf_counter() - start
    probs = logits.softmax(1).numpy()
    pred = logits.argmax(1).numpy()
    labels_np = labels.numpy()
    cm = np.bincount(labels_np * 10 + pred, minlength=100).reshape(10, 10)
    np.savetxt(OUT / f"confusion_{key}.csv", cm, delimiter=",", fmt="%d")
    np.savez_compressed(OUT / f"logits_{key}.npz", logits=logits.numpy(), labels=labels_np, indices=test_ids)
    losses = F.cross_entropy(logits, labels, reduction="none").numpy()
    for i, index in enumerate(test_ids):
        row = {"group": key, "index": int(index), "true": int(labels_np[i]),
               "pred": int(pred[i]), "confidence": float(probs[i].max()), "loss": float(losses[i])}
        row.update({f"p{c}": float(probs[i, c]) for c in range(10)})
        predictions.append(row)
    group_f1 = []
    for c in range(10):
        tp, support, predicted = int(cm[c, c]), int(cm[c].sum()), int(cm[:, c].sum())
        precision, recall = tp / predicted if predicted else 0.0, tp / support
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        group_f1.append(f1)
        class_metrics.append({"group": key, "label": c, "name": names[c], "precision": precision,
                              "recall": recall, "f1": f1, "support": support})
    summaries.append({"key": key, "name": name, "pretrained": pretrained, "best_epoch": best_epoch,
                      "best_val_loss": best_loss, "test_loss": test_loss, "accuracy": accuracy,
                      "correct": int(cm.trace()), "errors": int(cm.sum() - cm.trace()),
                      "macro_f1": float(np.mean(group_f1)), "parameters": parameters,
                      "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                      "seconds": seconds})
    save_rows(OUT / "predictions.csv", predictions)
    save_rows(OUT / "per_class.csv", class_metrics)
    print(f"最佳轮次 {best_epoch} | 测试损失 {test_loss:.4f} | 测试准确率 {accuracy:.2%} | 错分 {summaries[-1]['errors']} 张", flush=True)
    del optimizer, model, best_state

weights_path = ROOT / "data" / "torch_hub" / "checkpoints" / "resnet18-f37072fd.pth"
environment = {"python": platform.python_version(), "torch": torch.__version__,
               "torchvision": torchvision.__version__, "numpy": np.__version__,
               "device": str(device), "threads": torch.get_num_threads(),
               "weights_url": models.ResNet18_Weights.IMAGENET1K_V1.url,
               "weights_sha256": hashlib.sha256(weights_path.read_bytes()).hexdigest(),
               "split_sha256": split_hash}
summary = {"config": config, "environment": environment, "groups": summaries}
(OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print("两组均使用最佳验证损失对应的模型完成测试")

# %% 结果绘图
from make_figures import make_figures
make_figures()
print("实验完成，图片与逐样本预测保存在 results 目录")
