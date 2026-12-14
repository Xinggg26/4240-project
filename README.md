# 面向边缘部署的高效交通标志识别

香港科技大学 **COMP 4471 / ELEC 4240** 课程项目，作者：王仲星（Wang Zhongxing）。

在 GTSRB 数据集上做迁移学习、非结构化幅度剪枝（magnitude pruning）与 int8 训练后量化，并在准确率之外，同时测量部署后的文件大小与 CPU 推理延迟。报告还记录了一个会破坏标签的水平翻转（horizontal flip）数据增强 bug，以及一个 no-flip 对照组把测试准确率从 96.56% 提升到 99.17% 的过程。

## 文件说明

| 文件 | 说明 |
| --- | --- |
| `final_report.pdf` | 最终报告（CVPR 2026 版式，7 页） |
| `final_report.tex` | LaTeX 源文件 |
| `fig_*.png` | 报告用图（共 9 张） |
| `compression.ipynb` | 主要实验：微调、剪枝、量化、评估 |
| `compression_v2.ipynb` | no-flip 对照组与错误分析 |
| `confusion_matrix.csv` | baseline 的混淆矩阵 |
| `per_class_accuracy.csv` | baseline 的逐类准确率 |
| `project-proposal.md` | 原始项目 proposal |

> 本仓库中的最终报告已把作者邮箱替换为占位符。
> 模型权重（`*.pt`）与 GTSRB 数据集**未**纳入版本管理，可用 notebook 重新生成，或从下方来源下载。

## 复现方法

**环境：** Python 3.x、PyTorch 2.11.0、CUDA 12.8、torchvision。

**数据集** —— 德国交通标志识别基准（GTSRB）：

- 官网：<https://benchmark.ini.rub.de/>
- 下载后放到 `data/gtsrb/` 目录，notebook 会自动读取。
- 预期划分：39,209 张训练图 + 12,630 张测试图，43 个类别。

**步骤：**

1. 把 GTSRB 数据放入 `data/gtsrb/`。
2. 端到端运行 `compression.ipynb`：微调 ResNet18、按 50/70/90% 剪枝、量化为 int8，评估准确率 / 文件大小 / 延迟，并导出混淆矩阵。
3. 运行 `compression_v2.ipynb` 做 no-flip 对照组与错误分析。
4. 用 `pdflatex final_report.tex` 编译报告（需要 CVPR 2026 author kit，`cvpr.sty` 必须在 TeX 路径中）。

## 结果汇总

| 变体 | 测试准确率 (%) | 非零参数量 (M) | 文件大小 (MB) | 延迟 (ms) |
| --- | --- | --- | --- | --- |
| FP32 baseline | 96.56 | 11.20 | 44.87 | 19.4 |
| 剪枝 50% | 96.94 | 5.60 | 44.87 | 19.6 |
| 剪枝 70% | 96.59 | 3.37 | 44.87 | 18.1 |
| 剪枝 90% | 97.22 | 1.13 | 44.87 | 12.1 |
| INT8 量化 | 96.56 | 11.20 | 11.33 | 40.4 |
| No-flip baseline | 99.17 | — | — | — |
