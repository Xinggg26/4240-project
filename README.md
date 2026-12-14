# Efficient Traffic Sign Recognition for Edge Deployment

Course project for **COMP 4471 / ELEC 4240** (HKUST), by Wang Zhongxing.

Transfer learning, unstructured magnitude pruning, and int8 post-training quantization on GTSRB,
with accuracy measured alongside deployed file size and CPU latency. The report also documents a
label-breaking horizontal-flip augmentation bug and a no-flip control that lifts test accuracy
from 96.56% to 99.17%.

## Contents

| File | Description |
| --- | --- |
| `final_report.pdf` | Compiled final report (CVPR 2026 style, 7 pages) |
| `final_report.tex` | LaTeX source |
| `fig_*.png` | Figures used in the report (9 files) |
| `compression.ipynb` | Main experiments: fine-tuning, pruning, quantization, evaluation |
| `compression_v2.ipynb` | No-flip control and error analysis |
| `confusion_matrix.csv` | Baseline confusion matrix |
| `per_class_accuracy.csv` | Per-class accuracy of the baseline |
| `project-proposal.md` | Original project proposal |

> The final report in this repository has the author email replaced with a placeholder.
> Model weights (`*.pt`) and the GTSRB dataset are **not** tracked here; they can be regenerated
> with the notebooks or downloaded from the sources below.

## Reproducing

**Environment:** Python 3.x, PyTorch 2.11.0, CUDA 12.8, torchvision.

**Dataset** — German Traffic Sign Recognition Benchmark (GTSRB):

- Official site: <https://benchmark.ini.rub.de/>
- Download and place under `data/gtsrb/` so the notebooks find it.
- Expected split: 39,209 training images + 12,630 test images, 43 classes.

**Steps:**

1. Put the GTSRB data in `data/gtsrb/`.
2. Run `compression.ipynb` end-to-end: fine-tune ResNet18, prune at 50/70/90%, quantize to int8,
   evaluate accuracy / file size / latency, and export the confusion matrix.
3. Run `compression_v2.ipynb` for the no-flip control and error analysis.
4. Compile the report with `pdflatex final_report.tex` (requires the CVPR 2026 author kit:
   `cvpr.sty` must be on the TeX path).

## Results summary

| Variant | Test acc (%) | Nonzero params (M) | File (MB) | Latency (ms) |
| --- | --- | --- | --- | --- |
| FP32 baseline | 96.56 | 11.20 | 44.87 | 19.4 |
| Pruned 50% | 96.94 | 5.60 | 44.87 | 19.6 |
| Pruned 70% | 96.59 | 3.37 | 44.87 | 18.1 |
| Pruned 90% | 97.22 | 1.13 | 44.87 | 12.1 |
| INT8 quantized | 96.56 | 11.20 | 11.33 | 40.4 |
| No-flip baseline | 99.17 | — | — | — |
