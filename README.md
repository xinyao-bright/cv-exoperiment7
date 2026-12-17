# 实验七 ResNet 残差网络

姓名：薛昕瑶　学号：202410315005

## 一、实验目的

使用 ResNet-18 完成服饰图像分类，理解残差连接的作用，并比较加载预训练权重与随机初始化的训练效果。

## 二、数据与实验设置

参考文档的文字中有几处写成 MNIST，但实际代码读取的是 Fashion-MNIST，本实验使用同样的服饰数据。官方训练集有 60000 张图像，测试集有 10000 张，都是 28 × 28 的灰度图，共十类服饰。

![服饰样本](results/figures/samples.png)

参考文档的迁移对比部分使用 6000 张训练图和 1000 张测试图。本次在 CPU 上运行，按类别固定抽取 600 张训练图、200 张验证图和 1000 张测试图，每类分别为 60、20、100 张。训练和验证来自官方训练集，互不重叠；测试图只来自官方测试集。所有索引都已保存。

| 项目 | 本次设置 |
| --- | --- |
| 模型 | torchvision 官方 ResNet-18 |
| 输入 | 3 × 224 × 224 |
| 分类层 | 512 → 10 |
| 批量大小 | 16 |
| 训练轮数 | 每组 10 轮 |
| 优化器 | Adam |
| 学习率 | 两组均为 0.0001 |
| 随机种子 | 42 |
| 运行环境 | Python 3.13.7、PyTorch 2.11.0+cpu、CPU |

两组都训练全部参数，使用相同的数据、批次顺序和新分类头初始权重。预训练组加载 ImageNet 权重，另一组主干随机初始化。参考文档给两组设置了不同学习率，本次统一学习率，便于观察预训练起点在相同训练条件下的表现。

每轮记录训练和验证结果，按验证损失最低的轮次保存模型。训练完成后才对测试集评估一次，测试集不用于选择轮数或参数。

## 三、网络结构与主要代码

### 1. 残差连接

普通堆叠网络让输入经过连续变换，残差块则在变换结果上加回输入，再经过 ReLU。尺寸相同时，捷径直接传递输入；尺寸或通道数改变时，捷径用 1 × 1 卷积和批归一化对齐后相加。这为信息和梯度提供了较直接的通路，有助于深层网络优化，但不意味着训练中一定不会出现问题。

![残差块结构](results/figures/residual_block.png)

ResNet-18 包含 8 个基本残差块，每块有两层 3 × 3 卷积。替换分类层后的参数总数为 11181642，全部参与训练。下表是实际前向计算得到的形状，省略批量维。

| 阶段 | 输出形状 |
| --- | --- |
| 初始卷积 | 64 × 112 × 112 |
| 最大池化与第一组残差块 | 64 × 56 × 56 |
| 第二组残差块 | 128 × 28 × 28 |
| 第三组残差块 | 256 × 14 × 14 |
| 第四组残差块 | 512 × 7 × 7 |
| 全局平均池化 | 512 × 1 × 1 |
| 分类层 | 10 |

### 2. 数据预处理

图像缩放到 224 × 224，再复制为三个灰度通道。复制通道只是满足输入要求，并没有增加颜色信息。本次还使用预训练权重对应的均值和标准差做归一化，两组处理一致。

```python
transform = transforms.Compose([
    transforms.Resize(224),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
```

参考代码没有归一化，这是本次的明确调整。官方权重的完整变换还包含先缩放到 256 再中心裁剪到 224；本次沿用参考代码直接缩放到 224 的空间处理，仅采用官方均值和标准差。

### 3. 模型与训练

```python
weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
model = models.resnet18(weights=weights)
torch.manual_seed(seed + 1)
model.fc = nn.Linear(model.fc.in_features, 10)
model = model.to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
```

每轮切换到训练模式，计算交叉熵后反向传播。ResNet 的输出直接是类别得分张量，不需要取 `.logits`，也不需要在交叉熵前再加 Softmax。

```python
model.train()
for x, y in loader:
    x, y = x.to(device), y.to(device)
    optimizer.zero_grad(set_to_none=True)
    logits = model(x)
    loss = F.cross_entropy(logits, y)
    loss.backward()
    optimizer.step()
```

### 4. 验证与测试

评估时切换到评估模式，关闭梯度计算。损失按全部样本求平均，避免最后一个较小批次对结果产生不成比例的影响。

```python
model.eval()
with torch.no_grad():
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss_sum += F.cross_entropy(logits, y, reduction="sum").item()
        correct += (logits.argmax(1) == y).sum().item()
test_loss = loss_sum / len(loader.dataset)
accuracy = correct / len(loader.dataset)
```

## 四、实验结果与分析

### 1. 训练过程

![训练和验证曲线](results/figures/curves.png)

第一轮结束时，预训练组验证准确率为 76.00%，随机初始化组为 57.50%。两组最终选中的模型分别来自第 4 轮和第 10 轮，这些轮次由验证损失决定，与测试成绩无关。

预训练组最后一轮的训练准确率为 99.67%，验证准确率为 84.00%。训练表现继续改善，并没有带来同样幅度的验证提升，说明不能仅凭训练损失很低就认为模型已经学得足够好。

曲线中训练损失是在参数持续更新时统计的，验证损失则来自该轮结束后的评估模式，两者计算时的网络状态不同。对小样本实验，不能仅凭某一轮曲线的高低判断模型优劣。

### 2. 最终测试结果

| 组别 | 最佳轮次 | 测试损失 | 测试准确率 | 错分数量 | 宏平均 F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 预训练微调 | 4 | 0.4965 | 84.10% | 159 | 0.8406 |
| 随机初始化 | 10 | 0.7287 | 77.80% | 222 | 0.7775 |

![最终成绩与各类召回率](results/figures/comparison.png)

本次预训练组准确率高于随机初始化组 6.30 个百分点。这说明在当前数据量和固定训练条件下，两种初始化得到的结果存在差别。这里只运行了一个随机种子，不能据此概括所有训练设置，也不能与参考文档较大数据规模下的分数直接比较。

### 3. 混淆矩阵与错分样本

![两组混淆矩阵](results/figures/confusion.png)

混淆矩阵的行表示真实类别，列表示预测类别。预训练组中，外套被识别为衬衫的情况较多，共 20 张；衬衫的召回率为 63.00%，是该组最低的一类。相比数字分类，不同服饰常有相近的外形和轮廓，需要结合具体错误图像观察。

![预训练组错分样本](results/figures/errors.png)

上图按测试顺序展示预训练组最先出现的十张错分图像，标注原始测试集序号、真实类别、预测类别和置信度。较高置信度也可能对应错误预测，不能把它直接当作结果一定可靠的保证。

## 五、实验小结

本次完成了 ResNet-18 的服饰分类与迁移学习对比，预训练微调和随机初始化的测试准确率分别为 84.10% 和 77.80%。残差连接通过捷径与主分支相加，让深层网络更容易优化；预训练权重是否适合当前任务，还需要通过统一设置下的实际结果判断。少量训练图像仍会留下较多相近类别的混淆，后续可增加训练数据并用多个种子重复验证。

## 六、代码与复现

[完整 Notebook](experiment7.ipynb) 保存了主要实验代码和本次运行输出。[Python 程序](resnet_experiment.py) 用于重跑两组实验，[绘图程序](make_figures.py) 可从已有结果重新生成图片。[运行入口](run_notebook.py) 会同时更新实验数据、图片和 Notebook 输出。

```bash
python -m pip install -r requirements.txt
python run_notebook.py
python verify_results.py
```

请在仓库根目录运行。首次运行会下载 Fashion-MNIST 和官方预训练权重，原始数据与模型文件放在本地，不上传到仓库。最佳模型保存在 checkpoints 目录。

运行记录见 [history.csv](results/history.csv)，汇总见 [summary.json](results/summary.json)，逐样本预测见 [predictions.csv](results/predictions.csv)，数据划分见 [split_indices.npz](results/split_indices.npz)，独立核验见 [verification.json](results/verification.json)。

参考资料：教师提供的实验7参考文档 PDF、[ResNet 原论文](https://arxiv.org/abs/1512.03385)、[torchvision 模型说明](https://docs.pytorch.org/vision/0.26/models/generated/torchvision.models.resnet18.html)、[Fashion-MNIST 数据来源](https://github.com/zalandoresearch/fashion-mnist)。本文图像和数值均来自本次实际运行。
