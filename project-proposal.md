# Course Project Proposal — COMP 4471 & ELEC 4240

**Title:** Efficient Traffic Sign Recognition for Edge Deployment via Transfer Learning and Model Compression

**Team:** WANG ZHONGXING

---

## Proposal

Traffic sign recognition (TSR) is a classic perception task for autonomous driving and ADAS, but I want to approach it from the side that interests me most: not just how accurate a model can be, but whether it can actually run on the kind of embedded hardware that sits inside a car. Real deployed systems care about size, speed, and power almost as much as accuracy, so the actual question is the trade-off between the two. That framing is also why this feels like a natural fit for me — it ties my ECE background to deep learning rather than keeping the two separate.

To ground the work, I'll read up on standard CNN backbones (ResNet, MobileNet, EfficientNet), transfer learning and fine-tuning practices, and model-compression methods like pruning and quantization. I don't plan to reinvent any of this; I'll build on existing public resources such as torchvision pretrained weights and PyTorch's built-in pruning and quantization tools.

For data I'll use the German Traffic Sign Recognition Benchmark (GTSRB), a public dataset of about 50,000 images across 43 sign classes. It's a comfortable size for a single-person project — large enough to be meaningful, small enough to train quickly — and it needs no new data collection. Preprocessing is straightforward (resize, normalize), and I'll add some augmentation (random crop, rotation, color jitter) to keep the models from overfitting.

The plan is to fine-tune a few pretrained backbones on GTSRB, then compress the strongest ones with iterative magnitude pruning followed by quantization, and see where accuracy starts to fall off. What I'm really after is a picture of the compression frontier — the best accuracy achievable at each model size — rather than a single headline number.

Quantitatively I'll measure accuracy, macro-F1, and confusion matrices, and plot accuracy against parameter count and inference latency. Qualitatively I'll use Grad-CAM to check whether the compressed models are still looking at the sign itself, and dig into the most common misclassifications.

