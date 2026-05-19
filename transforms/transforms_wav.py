"""Transforms on raw wav samples."""
import random
import numpy as np
import librosa

import torch
from torch.utils.data import Dataset

def should_apply_transform(prob=0.5):
    """Transforms are only randomly applied with the given probability."""
    return random.random() < prob

class LoadAudio(object):
    """Loads an audio file into a numpy array.
    
    Args:
        sample_rate (int): Target sample rate for audio loading. Default is 16000.
    """

    def __init__(self, sample_rate=16000):
        """Initialize the LoadAudio transform.
        
        Args:
            sample_rate (int): Target sample rate for audio loading.
        """
        self.sample_rate = sample_rate

    def __call__(self, data):
        """Load audio from file path or create silence if path is empty.
        
        Args:
            data (dict): Dictionary containing 'path' key with audio file path.
            
        Returns:
            dict: Updated dictionary with 'samples' and 'sample_rate' keys.
        """
        path = data['path']
        if path:
            samples, sample_rate = librosa.load(path, self.sample_rate)
        else:
            sample_rate = self.sample_rate
            samples = np.zeros(sample_rate, dtype=np.float32)
        data['samples'] = samples
        data['sample_rate'] = sample_rate
        return data

class FixAudioLength(object):
    """Pad or truncate audio to a fixed length.
    
    Args:
        time (float): Target duration in seconds. Default is 1 second.
    """

    def __init__(self, time=1):
        """Initialize the FixAudioLength transform.
        
        Args:
            time (float): Target duration in seconds.
        """
        self.time = time

    def __call__(self, data):
        """Adjust audio length to the specified duration.
        
        Args:
            data (dict): Dictionary containing 'samples' and 'sample_rate' keys.
            
        Returns:
            dict: Updated dictionary with adjusted audio samples.
        """
        samples = data['samples']
        sample_rate = data['sample_rate']
        length = int(self.time * sample_rate)
        if length < len(samples):
            data['samples'] = samples[:length]
        elif length > len(samples):
            data['samples'] = np.pad(samples, (0, length - len(samples)), "constant")
        return data

class ChangeAmplitude(object):
    """Randomly change the amplitude of audio samples.
    
    Args:
        amplitude_range (tuple): Range for amplitude scaling factor. Default is (0.7, 1.1).
    """

    def __init__(self, amplitude_range=(0.7, 1.1)):
        """Initialize the ChangeAmplitude transform.
        
        Args:
            amplitude_range (tuple): Min and max values for amplitude scaling.
        """
        self.amplitude_range = amplitude_range

    def __call__(self, data):
        """Apply random amplitude scaling to audio samples.
        
        Args:
            data (dict): Dictionary containing 'samples' key.
            
        Returns:
            dict: Updated dictionary with modified audio samples.
        """
        if not should_apply_transform():
            return data

        data['samples'] = data['samples'] * random.uniform(*self.amplitude_range)
        return data

class ChangeSpeedAndPitchAudio(object):
    """Change the speed of audio, which also changes the pitch.
    
    Args:
        max_scale (float): Maximum scaling factor for speed change. Default is 0.2.
    """

    def __init__(self, max_scale=0.2):
        """Initialize the ChangeSpeedAndPitchAudio transform.
        
        Args:
            max_scale (float): Maximum percentage change in speed.
        """
        self.max_scale = max_scale

    def __call__(self, data):
        """Apply random speed and pitch change to audio.
        
        Args:
            data (dict): Dictionary containing 'samples' and 'sample_rate' keys.
            
        Returns:
            dict: Updated dictionary with modified audio samples.
        """
        if not should_apply_transform():
            return data

        samples = data['samples']
        sample_rate = data['sample_rate']
        scale = random.uniform(-self.max_scale, self.max_scale)
        speed_fac = 1.0 / (1 + scale)
        data['samples'] = np.interp(np.arange(0, len(samples), speed_fac), 
                                    np.arange(0, len(samples)), samples).astype(np.float32)
        return data

class StretchAudio(object):
    """Stretches audio duration randomly without changing pitch.
    
    Args:
        max_scale (float): Maximum scaling factor for time stretching. Default is 0.2.
    """

    def __init__(self, max_scale=0.2):
        """Initialize the StretchAudio transform.
        
        Args:
            max_scale (float): Maximum percentage change in duration.
        """
        self.max_scale = max_scale

    def __call__(self, data):
        """Apply random time stretching to audio.
        
        Args:
            data (dict): Dictionary containing 'samples' key.
            
        Returns:
            dict: Updated dictionary with stretched audio samples.
        """
        if not should_apply_transform():
            return data

        scale = random.uniform(-self.max_scale, self.max_scale)
        data['samples'] = librosa.effects.time_stretch(data['samples'], 1 + scale)
        return data

class TimeshiftAudio(object):
    """Shifts audio samples randomly in time.
    
    Args:
        max_shift_seconds (float): Maximum time shift in seconds. Default is 0.2.
    """

    def __init__(self, max_shift_seconds=0.2):
        """Initialize the TimeshiftAudio transform.
        
        Args:
            max_shift_seconds (float): Maximum shift duration in seconds.
        """
        self.max_shift_seconds = max_shift_seconds

    def __call__(self, data):
        """Apply random time shift to audio samples.
        
        Args:
            data (dict): Dictionary containing 'samples' and 'sample_rate' keys.
            
        Returns:
            dict: Updated dictionary with time-shifted audio samples.
        """
        if not should_apply_transform():
            return data

        samples = data['samples']
        sample_rate = data['sample_rate']
        max_shift = int(sample_rate * self.max_shift_seconds)
        shift = random.randint(-max_shift, max_shift)
        a = -min(0, shift)
        b = max(0, shift)
        samples = np.pad(samples, (a, b), "constant")
        data['samples'] = samples[:len(samples) - a] if a else samples[b:]
        return data

class AddBackgroundNoise(Dataset):
    """Adds random background noise to audio samples.
    
    Args:
        bg_dataset (Dataset): Dataset containing background noise samples.
        max_percentage (float): Maximum noise volume relative to signal. Default is 0.45.
    """

    def __init__(self, bg_dataset, max_percentage=0.45):
        """Initialize the AddBackgroundNoise transform.
        
        Args:
            bg_dataset (Dataset): Dataset containing background noise samples.
            max_percentage (float): Maximum noise mix percentage.
        """
        self.bg_dataset = bg_dataset
        self.max_percentage = max_percentage

    def __call__(self, data):
        """Add random background noise to audio samples.
        
        Args:
            data (dict): Dictionary containing 'samples' key.
            
        Returns:
            dict: Updated dictionary with noise-added audio samples.
        """
        if not should_apply_transform():
            return data

        samples = data['samples']
        noise = random.choice(self.bg_dataset)['samples']
        percentage = random.uniform(0, self.max_percentage)
        data['samples'] = samples * (1 - percentage) + noise * percentage
        return data

class ToMelSpectrogram(object):
    """Create mel spectrogram from audio samples.
    
    The result is a mel spectrogram matrix with shape (n_mels, time_frames).
    
    Args:
        n_mels (int): Number of mel frequency bands. Default is 32.
    """

    def __init__(self, n_mels=32):
        """Initialize the ToMelSpectrogram transform.
        
        Args:
            n_mels (int): Number of mel frequency bands.
        """
        self.n_mels = n_mels

    def __call__(self, data):
        """Convert audio samples to mel spectrogram.
        
        Args:
            data (dict): Dictionary containing 'samples' and 'sample_rate' keys.
            
        Returns:
            dict: Updated dictionary with 'mel_spectrogram' key.
        """
        samples = data['samples']
        sample_rate = data['sample_rate']

        s = librosa.feature.melspectrogram(samples, sr=sample_rate, n_mels=self.n_mels)
        data['mel_spectrogram'] = librosa.power_to_db(s, ref=np.max)

        return data

class ToTensor(object):
    """Convert numpy array to PyTorch tensor.
    
    Args:
        np_name (str): Key name of the numpy array in data dictionary.
        tensor_name (str): Key name for the output tensor in data dictionary.
        normalize (tuple): Optional (mean, std) tuple for normalization.
    """

    def __init__(self, np_name, tensor_name, normalize=None):
        """Initialize the ToTensor transform.
        
        Args:
            np_name (str): Key name of input numpy array.
            tensor_name (str): Key name for output tensor.
            normalize (tuple): Optional normalization parameters.
        """
        self.np_name = np_name
        self.tensor_name = tensor_name
        self.normalize = normalize

    def __call__(self, data):
        """Convert numpy array to PyTorch tensor.
        
        Args:
            data (dict): Dictionary containing numpy array at np_name key.
            
        Returns:
            dict: Updated dictionary with tensor at tensor_name key.
        """
        tensor = torch.FloatTensor(data[self.np_name])
        if self.normalize is not None:
            mean, std = self.normalize
            tensor -= mean
            tensor /= std
        data[self.tensor_name] = tensor
        return data
