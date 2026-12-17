import base64
import contextlib
import io
import json
import os
from pathlib import Path
import sys

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root))
os.chdir(root)
source = (root / "resnet_experiment.py").read_text(encoding="utf-8")
scope = {"__name__": "__main__"}
cells = [{"cell_type": "markdown", "metadata": {}, "source": [
    "# 实验七 ResNet 残差网络\n",
    "固定 600 张训练图、200 张验证图和 1000 张测试图。比较预训练微调和随机初始化，两组全部参数训练 10 轮。\n",
    "完整说明见仓库首页。请在仓库根目录按顺序运行全部单元格。\n"
]}]

class Tee(io.StringIO):
    def write(self, text):
        sys.__stdout__.write(text)
        sys.__stdout__.flush()
        return super().write(text)

for index, block in enumerate(source.split("# %% ")[1:], 1):
    title, code = block.split("\n", 1)
    print(f"\n--- {title} ---", flush=True)
    cells.append({"cell_type": "markdown", "metadata": {}, "source": [f"## {index}. {title}\n"]})
    output = Tee()
    with contextlib.redirect_stdout(output):
        exec(compile(code, f"resnet_experiment.py:cell{index}", "exec"), scope)
    outputs = [{"output_type": "stream", "name": "stdout", "text": output.getvalue().splitlines(True)}]
    if index == 5:
        for file in ["samples.png", "residual_block.png", "curves.png", "confusion.png", "errors.png", "comparison.png"]:
            outputs.append({"output_type": "display_data", "metadata": {}, "data": {
                "image/png": base64.b64encode((root / "results" / "figures" / file).read_bytes()).decode(),
                "text/plain": [file]}})
    cells.append({"cell_type": "code", "execution_count": index, "metadata": {},
                  "source": code.splitlines(True), "outputs": outputs})
for i, cell in enumerate(cells):
    cell["id"] = f"cell-{i:02d}"
nb = {"cells": cells, "metadata": {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": sys.version.split()[0]}},
    "nbformat": 4, "nbformat_minor": 5}
(root / "experiment7.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("已保存含实际运行输出的 experiment7.ipynb", flush=True)
