# Q-SpeechCommandsVGG

A PyTorch implementation for Google Speech Commands recognition using various deep learning architectures including VGG, ResNet, WideResNet, DenseNet, ResNeXt, and DPN.

## Overview

This project provides a complete pipeline for training and testing speech command recognition models on the Google Speech Commands dataset. It supports multiple state-of-the-art neural network architectures and includes data augmentation techniques to improve model generalization.

## Features

- **Multiple Model Architectures**: VGG, ResNet, WideResNet, DenseNet, ResNeXt, DPN
- **Data Augmentation**: Time stretching, pitch shifting, background noise addition, etc.
- **Mixup Training**: Supports mixup data augmentation for improved generalization
- **Multi-crop Testing**: Improves test accuracy through ensemble predictions
- **Kaggle Submission**: Generate submission files for Kaggle competitions

## Requirements

- Python 3.6+
- PyTorch 1.0+
- librosa
- torchvision
- torchnet
- tqdm
- numpy

## Installation

```bash
pip install torch torchvision librosa torchnet tqdm numpy
```

## Dataset Preparation

The Google Speech Commands dataset contains 1-second clips of 35 different words. This project focuses on 12 classes:

- `yes`, `no`, `up`, `down`, `left`, `right`, `on`, `off`, `stop`, `go`
- `unknown` (all other words)
- `silence` (generated silence)

### Download Dataset

```bash
cd datasets
bash download_speech_commands_dataset.sh
```

### Dataset Structure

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

## Training

### Basic Training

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

### Training with Mixup

```bash
python train.py \
    --train-dataset datasets/speech_commands/train \
    --valid-dataset datasets/speech_commands/valid \
    --model vgg19_bn \
    --mixup \
    --max-epochs 70
```

### Training Options

| Option | Description | Default |
|--------|-------------|---------|
| `--train-dataset` | Path to training dataset | `datasets/speech_commands/train` |
| `--valid-dataset` | Path to validation dataset | `datasets/speech_commands/valid` |
| `--background-noise` | Path to background noise | `datasets/speech_commands/train/_background_noise_` |
| `--model` | Model architecture | `vgg19_bn` |
| `--batch-size` | Batch size | `128` |
| `--learning-rate` | Learning rate | `1e-4` |
| `--max-epochs` | Maximum epochs | `70` |
| `--optim` | Optimizer (sgd/adam) | `sgd` |
| `--mixup` | Enable mixup training | `False` |
| `--resume` | Resume from checkpoint | `None` |

## Testing

### Basic Testing

```bash
python test_speech_commands.py \
    --dataset-dir datasets/speech_commands/test \
    --model checkpoints/best-acc-model.pth
```

### Testing with Multi-crop

```bash
python test_speech_commands.py \
    --dataset-dir datasets/speech_commands/test \
    --model checkpoints/best-acc-model.pth \
    --multi-crop
```

### Generate Kaggle Submission

```bash
python test_speech_commands.py \
    --dataset-dir datasets/speech_commands/test \
    --model checkpoints/best-acc-model.pth \
    --multi-crop \
    --generate-kaggle-submission \
    --kaggle-dataset-dir datasets/speech_commands/kaggle \
    --output submission.csv
```

## Supported Models

| Model | Description |
|-------|-------------|
| `vgg19_bn` | VGG-19 with batch normalization |
| `resnet18` | ResNet-18 |
| `resnet34` | ResNet-34 |
| `resnet50` | ResNet-50 |
| `resnet101` | ResNet-101 |
| `resnet152` | ResNet-152 |
| `wideresnet28_10` | WideResNet-28-10 |
| `wideresnet28_10D` | WideResNet-28-10 with dropout |
| `wideresnet52_10` | WideResNet-52-10 |
| `resnext29_8_64` | ResNeXt-29-8-64 |
| `dpn92` | DPN-92 |
| `densenet_bc_100_12` | DenseNet-BC-100-12 |
| `densenet_bc_250_24` | DenseNet-BC-250-24 |
| `densenet_bc_190_40` | DenseNet-BC-190-40 |

## Data Augmentation Techniques

The project implements various data augmentation techniques:

1. **ChangeAmplitude**: Randomly change audio amplitude
2. **ChangeSpeedAndPitchAudio**: Change speed and pitch
3. **StretchAudio**: Time stretching without pitch change
4. **TimeshiftAudio**: Random time shift
5. **AddBackgroundNoise**: Add random background noise
6. **StretchAudioOnSTFT**: Time stretching in frequency domain
7. **TimeshiftAudioOnSTFT**: Time shift in frequency domain

## Directory Structure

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
└── README.md
```

## References

1. **VGG**: Karen Simonyan, Andrew Zisserman. "Very Deep Convolutional Networks for Large-Scale Image Recognition." arXiv:1409.1556 (2014).

2. **ResNet**: Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun. "Deep Residual Learning for Image Recognition." arXiv:1512.03385 (2015).

3. **WideResNet**: Sergey Zagoruyko, Nikos Komodakis. "Wide Residual Networks." arXiv:1605.07146 (2016).

4. **DenseNet**: Gao Huang, Zhuang Liu, Kilian Q. Weinberger, Laurens van der Maaten. "Densely Connected Convolutional Networks." arXiv:1608.06993 (2016).

5. **ResNeXt**: Xie, S., Girshick, R., Dollár, P., Tu, Z., & He, K. "Aggregated residual transformations for deep neural networks." arXiv:1611.05431 (2016).

6. **DPN**: Yunpeng Chen, Jianan Li, Huaxin Xiao, Xiaojie Jin, Shuicheng Yan, Jiashi Feng. "Dual Path Networks." arXiv:1707.01629 (2017).

7. **Mixup**: Hongyi Zhang, Moustapha Cisse, Yann N. Dauphin, David Lopez-Paz. "mixup: Beyond Empirical Risk Minimization." arXiv:1710.09412 (2017).

8. **Google Speech Commands**: Warden, P. "Speech commands: A dataset for limited-vocabulary speech recognition." arXiv:1804.03209 (2018).

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- The model implementations are adapted from various open-source repositories:
  - [PyTorch Vision](https://github.com/pytorch/vision)
  - [WideResNet-pytorch](https://github.com/xternalz/WideResNet-pytorch)
  - [pytorch-classification](https://github.com/bearpaw/pytorch-classification)
  - [ResNeXt.pytorch](https://github.com/prlz77/ResNeXt.pytorch)
  - [mixup.pytorch](https://github.com/moskomule/mixup.pytorch)