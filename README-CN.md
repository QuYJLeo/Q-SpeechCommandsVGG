# Q-SpeechCommandsVGG

基于 PyTorch 的 Google Speech Commands 语音命令识别项目，支持多种深度学习架构，包括 VGG、ResNet、WideResNet、DenseNet、ResNeXt 和 DPN。

## 项目概述

本项目提供了完整的训练和测试管道，用于在 Google Speech Commands 数据集上进行语音命令识别。支持多种先进的神经网络架构，并包含数据增强技术以提高模型的泛化能力。

## 主要特性

- **多种模型架构**: VGG、ResNet、WideResNet、DenseNet、ResNeXt、DPN
- **数据增强**: 时间拉伸、音调变化、背景噪声添加等
- **Mixup 训练**: 支持 mixup 数据增强，提高泛化能力
- **多裁剪测试**: 通过集成预测提高测试准确率
- **Kaggle 提交**: 生成 Kaggle 竞赛提交文件

## 依赖要求

- Python 3.6+
- PyTorch 1.0+
- librosa
- torchvision
- torchnet
- tqdm
- numpy

## 安装方法

```bash
pip install torch torchvision librosa torchnet tqdm numpy
```

## 数据集准备

Google Speech Commands 数据集包含 35 个不同单词的 1 秒音频片段。本项目关注 12 个类别：

- `yes`, `no`, `up`, `down`, `left`, `right`, `on`, `off`, `stop`, `go`
- `unknown`（所有其他单词）
- `silence`（生成的静音）

### 下载数据集

```bash
cd datasets
bash download_speech_commands_dataset.sh
```

### 数据集结构

```
datasets/
└── speech_commands/
    ├── train/
    │   ├── yes/
    │   ├── no/
    │   ├── ...
    │   └── _background_noise_/
    ├── valid/
    │   ├── yes/
    │   ├── no/
    │   └── ...
    └── test/
        ├── yes/
        ├── no/
        └── ...
```

## 训练

### 基础训练

```bash
python train.py \
    --train-dataset datasets/speech_commands/train \
    --valid-dataset datasets/speech_commands/valid \
    --background-noise datasets/speech_commands/train/_background_noise_ \
    --model vgg19_bn \
    --batch-size 128 \
    --learning-rate 1e-4 \
    --max-epochs 70
```

### 使用 Mixup 训练

```bash
python train.py \
    --train-dataset datasets/speech_commands/train \
    --valid-dataset datasets/speech_commands/valid \
    --model vgg19_bn \
    --mixup \
    --max-epochs 70
```

### 训练选项

| 选项 | 描述 | 默认值 |
|--------|-------------|---------|
| `--train-dataset` | 训练数据集路径 | `datasets/speech_commands/train` |
| `--valid-dataset` | 验证数据集路径 | `datasets/speech_commands/valid` |
| `--background-noise` | 背景噪声路径 | `datasets/speech_commands/train/_background_noise_` |
| `--model` | 模型架构 | `vgg19_bn` |
| `--batch-size` | 批次大小 | `128` |
| `--learning-rate` | 学习率 | `1e-4` |
| `--max-epochs` | 最大训练轮数 | `70` |
| `--optim` | 优化器 (sgd/adam) | `sgd` |
| `--mixup` | 启用 mixup 训练 | `False` |
| `--resume` | 从检查点恢复 | `None` |

## 测试

### 基础测试

```bash
python test_speech_commands.py \
    --dataset-dir datasets/speech_commands/test \
    --model checkpoints/best-acc-model.pth
```

### 使用多裁剪测试

```bash
python test_speech_commands.py \
    --dataset-dir datasets/speech_commands/test \
    --model checkpoints/best-acc-model.pth \
    --multi-crop
```

### 生成 Kaggle 提交文件

```bash
python test_speech_commands.py \
    --dataset-dir datasets/speech_commands/test \
    --model checkpoints/best-acc-model.pth \
    --multi-crop \
    --generate-kaggle-submission \
    --kaggle-dataset-dir datasets/speech_commands/kaggle \
    --output submission.csv
```

## 支持的模型

| 模型 | 描述 |
|-------|-------------|
| `vgg19_bn` | VGG-19 带批归一化 |
| `resnet18` | ResNet-18 |
| `resnet34` | ResNet-34 |
| `resnet50` | ResNet-50 |
| `resnet101` | ResNet-101 |
| `resnet152` | ResNet-152 |
| `wideresnet28_10` | WideResNet-28-10 |
| `wideresnet28_10D` | WideResNet-28-10 带 dropout |
| `wideresnet52_10` | WideResNet-52-10 |
| `resnext29_8_64` | ResNeXt-29-8-64 |
| `dpn92` | DPN-92 |
| `densenet_bc_100_12` | DenseNet-BC-100-12 |
| `densenet_bc_250_24` | DenseNet-BC-250-24 |
| `densenet_bc_190_40` | DenseNet-BC-190-40 |

## 数据增强技术

项目实现了多种数据增强技术：

1. **ChangeAmplitude**: 随机改变音频振幅
2. **ChangeSpeedAndPitchAudio**: 改变速度和音调
3. **StretchAudio**: 时间拉伸（不改变音调）
4. **TimeshiftAudio**: 随机时移
5. **AddBackgroundNoise**: 添加随机背景噪声
6. **StretchAudioOnSTFT**: 频域时间拉伸
7. **TimeshiftAudioOnSTFT**: 频域时移

## 目录结构

```
Q-SpeechCommandsVGG/
├── datasets/
│   ├── __init__.py
│   └── speech_commands_dataset.py
├── models/
│   ├── __init__.py
│   ├── vgg.py
│   ├── resnet.py
│   ├── wideresnet.py
│   ├── densenet.py
│   ├── resnext.py
│   └── dpn.py
├── transforms/
│   ├── __init__.py
│   ├── transforms_wav.py
│   └── transforms_stft.py
├── checkpoints/
├── mixup.py
├── train_speech_commands.py
├── test_speech_commands.py
├── README.md
└── README-CN.md
```

## 参考文献

1. **VGG**: Karen Simonyan, Andrew Zisserman. "Very Deep Convolutional Networks for Large-Scale Image Recognition." arXiv:1409.1556 (2014).

2. **ResNet**: Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun. "Deep Residual Learning for Image Recognition." arXiv:1512.03385 (2015).

3. **WideResNet**: Sergey Zagoruyko, Nikos Komodakis. "Wide Residual Networks." arXiv:1605.07146 (2016).

4. **DenseNet**: Gao Huang, Zhuang Liu, Kilian Q. Weinberger, Laurens van der Maaten. "Densely Connected Convolutional Networks." arXiv:1608.06993 (2016).

5. **ResNeXt**: Xie, S., Girshick, R., Dollár, P., Tu, Z., & He, K. "Aggregated residual transformations for deep neural networks." arXiv:1611.05431 (2016).

6. **DPN**: Yunpeng Chen, Jianan Li, Huaxin Xiao, Xiaojie Jin, Shuicheng Yan, Jiashi Feng. "Dual Path Networks." arXiv:1707.01629 (2017).

7. **Mixup**: Hongyi Zhang, Moustapha Cisse, Yann N. Dauphin, David Lopez-Paz. "mixup: Beyond Empirical Risk Minimization." arXiv:1710.09412 (2017).

8. **Google Speech Commands**: Warden, P. "Speech commands: A dataset for limited-vocabulary speech recognition." arXiv:1804.03209 (2018).

## 许可证

本项目采用 MIT 许可证 - 详见 LICENSE 文件。

## 致谢

- 模型实现改编自多个开源仓库：
  - [PyTorch Vision](https://github.com/pytorch/vision)
  - [WideResNet-pytorch](https://github.com/xternalz/WideResNet-pytorch)
  - [pytorch-classification](https://github.com/bearpaw/pytorch-classification)
  - [ResNeXt.pytorch](https://github.com/prlz77/ResNeXt.pytorch)
  - [mixup.pytorch](https://github.com/moskomule/mixup.pytorch)