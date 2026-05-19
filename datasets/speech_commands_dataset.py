"""Google speech commands dataset."""
import os
import numpy as np
import librosa
from torch.utils.data import Dataset

__all__ = [ 'CLASSES', 'SpeechCommandsDataset', 'BackgroundNoiseDataset' ]

CLASSES = 'unknown, silence, yes, no, up, down, left, right, on, off, stop, go'.split(', ')

class SpeechCommandsDataset(Dataset):
    """Google Speech Commands dataset.
    
    Only 'yes', 'no', 'up', 'down', 'left', 'right', 'on', 'off', 'stop' and 'go' 
    are treated as known classes. All other classes are used as 'unknown' samples.
    
    See for more information: https://www.kaggle.com/c/tensorflow-speech-recognition-challenge
    
    Args:
        folder (str): Path to the dataset directory.
        transform (callable): Optional transform to be applied on a sample.
        classes (list): List of class labels. Default is CLASSES.
        silence_percentage (float): Percentage of silence samples to add. Default is 0.1.
    """

    def __init__(self, folder, transform=None, classes=CLASSES, silence_percentage=0.1):
        """Initialize the SpeechCommandsDataset.
        
        Args:
            folder (str): Path to the dataset directory.
            transform (callable): Optional transform to be applied on a sample.
            classes (list): List of class labels.
            silence_percentage (float): Percentage of silence samples to add.
        """
        all_classes = [d for d in os.listdir(folder) if os.path.isdir(os.path.join(folder, d)) and not d.startswith('_')]

        class_to_idx = {classes[i]: i for i in range(len(classes))}
        for c in all_classes:
            if c not in class_to_idx:
                class_to_idx[c] = 0

        data = []
        for c in all_classes:
            d = os.path.join(folder, c)
            target = class_to_idx[c]
            for f in os.listdir(d):
                path = os.path.join(d, f)
                data.append((path, target))

        data += [('', class_to_idx['silence'])] * int(len(data) * silence_percentage)

        self.classes = classes
        self.data = data
        self.transform = transform

    def __len__(self):
        """Return the number of samples in the dataset.
        
        Returns:
            int: Number of samples.
        """
        return len(self.data)

    def __getitem__(self, index):
        """Get a sample from the dataset.
        
        Args:
            index (int): Index of the sample to retrieve.
            
        Returns:
            dict: Dictionary containing 'path' and 'target' keys, optionally transformed.
        """
        path, target = self.data[index]
        data = {'path': path, 'target': target}

        if self.transform is not None:
            data = self.transform(data)

        return data

    def make_weights_for_balanced_classes(self):
        """Compute weights for balanced class sampling.
        
        Adopted from: https://discuss.pytorch.org/t/balanced-sampling-between-classes-with-torchvision-dataloader/2703/3
        
        Returns:
            numpy.ndarray: Array of weights for each sample.
        """
        nclasses = len(self.classes)
        count = np.zeros(nclasses)
        for item in self.data:
            count[item[1]] += 1

        N = float(sum(count))
        weight_per_class = N / count
        weight = np.zeros(len(self))
        for idx, item in enumerate(self.data):
            weight[idx] = weight_per_class[item[1]]
        return weight

class BackgroundNoiseDataset(Dataset):
    """Dataset for silence/background noise samples.
    
    Args:
        folder (str): Path to the background noise directory.
        transform (callable): Optional transform to be applied on a sample.
        sample_rate (int): Target sample rate. Default is 16000.
        sample_length (float): Length of each sample in seconds. Default is 1.
    """

    def __init__(self, folder, transform=None, sample_rate=16000, sample_length=1):
        """Initialize the BackgroundNoiseDataset.
        
        Args:
            folder (str): Path to the background noise directory.
            transform (callable): Optional transform to be applied on a sample.
            sample_rate (int): Target sample rate.
            sample_length (float): Length of each sample in seconds.
        """
        audio_files = [d for d in os.listdir(folder) if os.path.isfile(os.path.join(folder, d)) and d.endswith('.wav')]
        samples = []
        for f in audio_files:
            path = os.path.join(folder, f)
            s, sr = librosa.load(path, sample_rate)
            samples.append(s)

        samples = np.hstack(samples)
        c = int(sample_rate * sample_length)
        r = len(samples) // c
        self.samples = samples[:r * c].reshape(-1, c)
        self.sample_rate = sample_rate
        self.classes = CLASSES
        self.transform = transform
        self.path = folder

    def __len__(self):
        """Return the number of background noise samples.
        
        Returns:
            int: Number of samples.
        """
        return len(self.samples)

    def __getitem__(self, index):
        """Get a background noise sample.
        
        Args:
            index (int): Index of the sample to retrieve.
            
        Returns:
            dict: Dictionary containing 'samples', 'sample_rate', 'target', and 'path' keys.
        """
        data = {'samples': self.samples[index], 'sample_rate': self.sample_rate, 'target': 1, 'path': self.path}

        if self.transform is not None:
            data = self.transform(data)

        return data
