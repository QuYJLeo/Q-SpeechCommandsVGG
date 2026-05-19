#!/usr/bin/env python
"""Train a CNN for Google speech commands."""

import argparse
import time
from tqdm import *
import torch
from torch.autograd import Variable
from torch.utils.data import DataLoader
from torch.utils.data.sampler import WeightedRandomSampler
from torchvision.transforms import *
import models
from datasets import *
from transforms import *
from mixup import *
torch.backends.cudnn.benchmark = True


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
parser.add_argument("--train-dataset", type=str, default='datasets/speech_commands/train', help='path of train dataset')
parser.add_argument("--valid-dataset", type=str, default='datasets/speech_commands/valid', help='path of validation dataset')
parser.add_argument("--background-noise", type=str, default='datasets/speech_commands/train/_background_noise_', help='path of background noise')
parser.add_argument("--comment", type=str, default='', help='comment in tensorboard title')
parser.add_argument("--batch-size", type=int, default=128, help='batch size')
parser.add_argument("--weight-decay", type=float, default=1e-2, help='weight decay')
parser.add_argument("--optim", choices=['sgd', 'adam'], default='sgd', help='choices of optimization algorithms')
parser.add_argument("--learning-rate", type=float, default=1e-4, help='learning rate for optimization')
parser.add_argument("--lr-scheduler", choices=['plateau', 'step'], default='plateau', help='method to adjust learning rate')
parser.add_argument("--lr-scheduler-patience", type=int, default=5, help='lr scheduler plateau: Number of epochs with no improvement after which learning rate will be reduced')
parser.add_argument("--lr-scheduler-step-size", type=int, default=50, help='lr scheduler step: number of epochs of learning rate decay.')
parser.add_argument("--lr-scheduler-gamma", type=float, default=0.1, help='learning rate is multiplied by the gamma to decrease it')
parser.add_argument("--max-epochs", type=int, default=70, help='max number of epochs')
parser.add_argument("--resume", type=str, help='checkpoint file to resume')
parser.add_argument("--model", choices=models.available_models, default=models.available_models[0], help='model of NN') # vgg19_bn
parser.add_argument("--input", choices=['mel32'], default='mel32', help='input of NN')
parser.add_argument('--mixup', action='store_true', help='use mixup')
args = parser.parse_args()

n_mels = 32
if args.input == 'mel40':
    n_mels = 40


data_aug_transform = Compose([
    ChangeAmplitude(),      # 随机改变音频的振幅.
    ChangeSpeedAndPitchAudio(),  # 改变音频的速度。这个变换也改变了音频的音高。
    FixAudioLength(), # 将音频插入或截断为固定长度。
    ToSTFT(), # 应用于音频上的短时傅里叶变换。
    StretchAudioOnSTFT(), # 在频域上拉伸音频。
    TimeshiftAudioOnSTFT(), # 一个简单的频域时移而不与exp相乘。
    FixSTFTDimension()  # 在频域上的时间轴上填充或截断，在拉伸、时移等后应用。
])

bg_dataset = BackgroundNoiseDataset(args.background_noise, data_aug_transform)
add_bg_noise = AddBackgroundNoiseOnSTFT(bg_dataset)  # 在频域上添加随机背景噪声



train_feature_transform = Compose([
    ToMelSpectrogramFromSTFT(n_mels=n_mels),
    DeleteSTFT(),
    ToTensor('mel_spectrogram', 'input')])
train_dataset = SpeechCommandsDataset(args.train_dataset,
                                Compose([LoadAudio(),
                                         data_aug_transform,
                                         add_bg_noise,
                                         train_feature_transform]))

valid_feature_transform = Compose([
    ToMelSpectrogram(n_mels=n_mels),
    ToTensor('mel_spectrogram', 'input')])
valid_dataset = SpeechCommandsDataset(args.valid_dataset,
                                Compose([LoadAudio(),
                                         FixAudioLength(),
                                         valid_feature_transform]))

weights = train_dataset.make_weights_for_balanced_classes()
sampler = WeightedRandomSampler(weights, len(weights))
train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=sampler, pin_memory=True, num_workers=0)
valid_dataloader = DataLoader(valid_dataset, batch_size=args.batch_size, shuffle=False, pin_memory=True, num_workers=0)




model = models.create_model(model_name=args.model, num_classes=len(CLASSES), in_channels=1)
model = model.to(torch.device('cuda'))

criterion = torch.nn.CrossEntropyLoss()

if args.optim == 'sgd':
    optimizer = torch.optim.SGD(model.parameters(), lr=args.learning_rate, momentum=0.9, weight_decay=args.weight_decay)
else:
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

start_timestamp = int(time.time()*1000)
start_epoch = 0
best_accuracy = 0
best_loss = 1e100
global_step = 0

if args.resume:
    print("resuming a checkpoint '%s'" % args.resume)
    checkpoint = torch.load(args.resume)
    model.load_state_dict(checkpoint['state_dict'])
    model.float()
    optimizer.load_state_dict(checkpoint['optimizer'])

    best_accuracy = checkpoint.get('accuracy', best_accuracy)
    best_loss = checkpoint.get('loss', best_loss)
    start_epoch = checkpoint.get('epoch', start_epoch)
    global_step = checkpoint.get('step', global_step)

    del checkpoint  # reduce memory

if args.lr_scheduler == 'plateau':
    lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=args.lr_scheduler_patience, factor=args.lr_scheduler_gamma)
else:
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.lr_scheduler_step_size, gamma=args.lr_scheduler_gamma, last_epoch=start_epoch-1)

def get_lr():
    """Get the current learning rate from the optimizer.
    
    Returns:
        float: Current learning rate.
    """
    return optimizer.param_groups[0]['lr']


def train(epoch):
    """Train the model for one epoch.
    
    Args:
        epoch (int): Current epoch number.
    """
    global global_step
    print("epoch %3d with lr=%.02e" % (epoch, get_lr()))
    phase = 'train'

    model.train()

    running_loss = 0.0
    it = 0
    correct = 0
    total = 0

    pbar = tqdm(train_dataloader, unit="audios", unit_scale=train_dataloader.batch_size)
    for batch in pbar:
        inputs = batch['input']
        inputs = torch.unsqueeze(inputs, 1)
        targets = batch['target']

        if args.mixup:
            inputs, targets = mixup(inputs, targets, num_classes=len(CLASSES))

        inputs = Variable(inputs, requires_grad=True)
        targets = Variable(targets, requires_grad=False)

        inputs = inputs.cuda()
        targets = targets.cuda()

        outputs = model(inputs)
        if args.mixup:
            loss = mixup_cross_entropy_loss(outputs, targets)
        else:
            loss = criterion(outputs, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        it += 1
        global_step += 1
        running_loss += loss.item()
        pred = outputs.data.max(1, keepdim=True)[1]
        if args.mixup:
            targets = batch['target']
            targets = Variable(targets, requires_grad=False).cuda()
        correct += pred.eq(targets.data.view_as(pred)).sum()
        total += targets.size(0)

        print('%s/loss' % phase, loss.item(), global_step)

        pbar.set_postfix({
            'loss': "%.05f" % (running_loss / it),
            'acc': "%.02f%%" % (100 * correct / total)
        })

    accuracy = correct / total
    epoch_loss = running_loss / it
    print('%s/accuracy' % phase, 100 * accuracy, epoch)
    print('%s/epoch_loss' % phase, epoch_loss, epoch)

def valid(epoch):
    """Validate the model on the validation dataset.
    
    Args:
        epoch (int): Current epoch number.
        
    Returns:
        float: Validation loss for the epoch.
    """
    global best_accuracy, best_loss, global_step
    phase = 'valid'
    model.eval()

    running_loss = 0.0
    it = 0
    correct = 0
    total = 0

    pbar = tqdm(valid_dataloader, unit="audios", unit_scale=valid_dataloader.batch_size)
    for batch in pbar:
        inputs = batch['input']
        inputs = torch.unsqueeze(inputs, 1)
        targets = batch['target']

        inputs = Variable(inputs, volatile=True)
        targets = Variable(targets, requires_grad=False)

        inputs = inputs.cuda()
        targets = targets.cuda()

        outputs = model(inputs)
        loss = criterion(outputs, targets)

        it += 1
        global_step += 1
        running_loss += loss.item()
        pred = outputs.data.max(1, keepdim=True)[1]
        correct += pred.eq(targets.data.view_as(pred)).sum()
        total += targets.size(0)

        print('%s/loss' % phase, loss.item(), global_step)

        pbar.set_postfix({
            'loss': "%.05f" % (running_loss / it),
            'acc': "%.02f%%" % (100 * correct / total)
        })

    accuracy = correct / total
    epoch_loss = running_loss / it
    print('%s/accuracy' % phase, 100 * accuracy, epoch)
    print('%s/epoch_loss' % phase, epoch_loss, epoch)

    checkpoint = {
        'epoch': epoch,
        'step': global_step,
        'state_dict': model.state_dict(),
        'loss': epoch_loss,
        'accuracy': accuracy,
        'optimizer': optimizer.state_dict(),
    }

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        torch.save(checkpoint, 'checkpoints/best-loss-speech-commands-checkpoint.pth')
        torch.save(model, 'checkpoints/best-loss-model.pth')
    if epoch_loss < best_loss:
        best_loss = epoch_loss
        torch.save(checkpoint, 'checkpoints/best-acc-speech-commands-checkpoint.pth')
        torch.save(model, 'checkpoints/best-acc-model.pth')

    torch.save(checkpoint, 'checkpoints/last-speech-commands-checkpoint.pth')
    del checkpoint

    return epoch_loss





if __name__ == '__main__':
    for epoch in range(start_epoch, args.max_epochs):
        if args.lr_scheduler == 'step':
            lr_scheduler.step()
        # 训练
        train(epoch)
        # 验证
        epoch_loss = valid(epoch)

        if args.lr_scheduler == 'plateau':
            lr_scheduler.step(metrics=epoch_loss)
        print("best accuracy: %.02f%%, best loss %f" % (100*best_accuracy, best_loss))
