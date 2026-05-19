#!/usr/bin/env python
import numpy as np
import torch
from torch.autograd import Variable
from torch.utils.data import DataLoader
from torchvision.transforms import *
from datasets import *
from transforms import *
import models

feature_transform = Compose([ToMelSpectrogram(n_mels=32), ToTensor('mel_spectrogram', 'input')])


def inference_test_dataset():
    test_dataset = SpeechCommandsDataset('datasets/speech_commands/test',
                                         Compose(
                                             [LoadAudio(),
                                              FixAudioLength(),
                                              feature_transform]), silence_percentage=0)
    test_dataloader = DataLoader(test_dataset, batch_size=1, shuffle=False, sampler=None, pin_memory=True,
                                 num_workers=0)

    model = models.create_model(model_name=models.available_models[0], num_classes=len(CLASSES), in_channels=1)
    checkpoint = torch.load('./checkpoints/last-checkpoint.pth')
    model.load_state_dict(checkpoint['state_dict'])
    model.float()
    model.cuda()
    model.eval()  # Set model to evaluate mode

    correct = 0
    total = 0
    predictions = {}
    probabilities = {}


    for batch in test_dataloader:
        # print("batch: ", batch)
        inputs = batch['input']  # torch.Size([1, 32, 32])
        inputs = torch.unsqueeze(inputs, 1) # torch.Size([1, 1, 32, 32])
        targets = batch['target']

        inputs = Variable(inputs,  requires_grad=False)
        targets = Variable(targets, requires_grad=False)

        inputs = inputs.cuda()
        targets = targets.cuda()
        # print(inputs.shape)  # torch.Size([1, 1, 32, 32])

        # forward
        with torch.no_grad():
            outputs = model(inputs)
        outputs = torch.nn.functional.softmax(outputs, dim=1)

        # statistics
        pred = outputs.data.max(1, keepdim=True)[1]

        print("outputs: ", outputs.cpu().numpy())
        print("pred: ", pred, "targets: ", targets)
        correct += pred.eq(targets.data.view_as(pred)).sum()
        total += targets.size(0)

        filenames = batch['path']
        for j in range(len(pred)):
            fn = filenames[j]
            predictions[fn] = pred[j][0]
            probabilities[fn] = outputs.data[j].tolist()

    accuracy = correct/total
    print("accuracy: %f%%" % (100*accuracy))


def inference_audio_file():
    all_classes = ['bed', 'bird', 'cat', 'dog', 'down', 'eight', 'five', 'four', 'go', 'happy', 'house', 'left',
                   'marvin', 'nine', 'no', 'off', 'on', 'one', 'right', 'seven', 'sheila', 'six', 'stop', 'three',
                   'tree', 'two', 'up', 'wow', 'yes', 'zero']

    class_to_idx = {'unknown': 0, 'silence': 1, 'yes': 2, 'no': 3, 'up': 4, 'down': 5, 'left': 6, 'right': 7, 'on': 8,
                   'off': 9, 'stop': 10, 'go': 11, 'bed': 0, 'bird': 0, 'cat': 0, 'dog': 0, 'eight': 0, 'five': 0,
                   'four': 0, 'happy': 0, 'house': 0, 'marvin': 0, 'nine': 0, 'one': 0, 'seven': 0, 'sheila': 0,
                   'six': 0, 'three': 0, 'tree': 0, 'two': 0, 'wow': 0, 'zero': 0}


    model = models.create_model(model_name=models.available_models[0], num_classes=len(CLASSES), in_channels=1)
    checkpoint = torch.load('./checkpoints/best-acc-checkpoint.pth', weights_only=False)
    model.load_state_dict(checkpoint['state_dict'])
    model.float()
    model.cuda()
    model.eval()  # Set model to evaluate mode

    transform = Compose([LoadAudio(), FixAudioLength(), feature_transform])


    # path = 'datasets/speech_commands/test/yes/1b4c9b89_nohash_2.wav'
    path = r'F:\ASR\SpeechCommands_VGG\datasets\speech_commands\valid\on\6d0ad764_nohash_1.wav'
    # path = r'F:\Cplusplus\LibrosaCpp\sample\p225_002.wav'
    batch = transform({'path': path})
    inputs = batch['input']
    inputs = torch.unsqueeze(inputs, 0) # torch.Size([1, 1, 32, 32])
    inputs = torch.unsqueeze(inputs, 1) # torch.Size([1, 1, 32, 32])

    inputs = Variable(inputs,  requires_grad=False)

    # forward
    with torch.no_grad():
        outputs = model(inputs.cuda())
    outputs = torch.nn.functional.softmax(outputs, dim=1)

    # statistics
    # pred = outputs.data.max(1, keepdim=True)[1]
    outputs = torch.squeeze(outputs.cpu())
    outputs = outputs.numpy().tolist()
    outputs = [round(x, 4) for x in outputs]
    print("outputs: ", outputs)
    score = max(outputs)
    if score >= 0.97:
        pred = outputs.index(max(outputs))
    else:
        pred = -1
    print("pred: ", pred)
    exit()



if __name__ == '__main__':
    # inference_test_dataset()
    inference_audio_file()
