"""Transforms on the short time fourier transforms of wav samples."""
import random

import numpy as np
import librosa

from torch.utils.data import Dataset

from .transforms_wav import should_apply_transform

class ToSTFT(object):
    """Apply Short-Time Fourier Transform (STFT) to audio samples.
    
    Args:
        n_fft (int): Number of FFT points. Default is 2048.
        hop_length (int): Number of samples between successive frames. Default is 512.
    """

    def __init__(self, n_fft=2048, hop_length=512):
        """Initialize the ToSTFT transform.
        
        Args:
            n_fft (int): Number of FFT points.
            hop_length (int): Number of samples between successive frames.
        """
        self.n_fft = n_fft
        self.hop_length = hop_length

    def __call__(self, data):
        """Compute STFT from audio samples.
        
        Args:
            data (dict): Dictionary containing 'samples' and 'sample_rate' keys.
            
        Returns:
            dict: Updated dictionary with 'stft', 'n_fft', 'hop_length', and 'stft_shape' keys.
        """
        samples = data['samples']
        sample_rate = data['sample_rate']
        data['n_fft'] = self.n_fft
        data['hop_length'] = self.hop_length
        data['stft'] = librosa.stft(samples, n_fft=self.n_fft, hop_length=self.hop_length)
        data['stft_shape'] = data['stft'].shape
        return data

class StretchAudioOnSTFT(object):
    """Stretch audio in the frequency domain using phase vocoder.
    
    Args:
        max_scale (float): Maximum scaling factor for time stretching. Default is 0.2.
    """

    def __init__(self, max_scale=0.2):
        """Initialize the StretchAudioOnSTFT transform.
        
        Args:
            max_scale (float): Maximum percentage change in duration.
        """
        self.max_scale = max_scale

    def __call__(self, data):
        """Apply time stretching in frequency domain.
        
        Args:
            data (dict): Dictionary containing 'stft', 'sample_rate', and 'hop_length' keys.
            
        Returns:
            dict: Updated dictionary with stretched STFT.
        """
        if not should_apply_transform():
            return data

        stft = data['stft']
        sample_rate = data['sample_rate']
        hop_length = data['hop_length']
        scale = random.uniform(-self.max_scale, self.max_scale)
        stft_stretch = librosa.core.phase_vocoder(stft, 1 + scale, hop_length=hop_length)
        data['stft'] = stft_stretch
        return data

class TimeshiftAudioOnSTFT(object):
    """Apply time shift in the frequency domain.
    
    A simple time shift in frequency domain without multiplying by exp.
    
    Args:
        max_shift (int): Maximum number of frames to shift. Default is 8.
    """

    def __init__(self, max_shift=8):
        """Initialize the TimeshiftAudioOnSTFT transform.
        
        Args:
            max_shift (int): Maximum number of frames to shift.
        """
        self.max_shift = max_shift

    def __call__(self, data):
        """Apply random time shift in frequency domain.
        
        Args:
            data (dict): Dictionary containing 'stft' key.
            
        Returns:
            dict: Updated dictionary with time-shifted STFT.
        """
        if not should_apply_transform():
            return data

        stft = data['stft']
        shift = random.randint(-self.max_shift, self.max_shift)
        a = -min(0, shift)
        b = max(0, shift)
        stft = np.pad(stft, ((0, 0), (a, b)), "constant")
        if a == 0:
            stft = stft[:, b:]
        else:
            stft = stft[:, 0:-a]
        data['stft'] = stft
        return data

class AddBackgroundNoiseOnSTFT(Dataset):
    """Add random background noise in the frequency domain.
    
    Args:
        bg_dataset (Dataset): Dataset containing background noise STFT samples.
        max_percentage (float): Maximum noise volume relative to signal. Default is 0.45.
    """

    def __init__(self, bg_dataset, max_percentage=0.45):
        """Initialize the AddBackgroundNoiseOnSTFT transform.
        
        Args:
            bg_dataset (Dataset): Dataset containing background noise STFT samples.
            max_percentage (float): Maximum noise mix percentage.
        """
        self.bg_dataset = bg_dataset
        self.max_percentage = max_percentage

    def __call__(self, data):
        """Add random background noise to STFT.
        
        Args:
            data (dict): Dictionary containing 'stft' key.
            
        Returns:
            dict: Updated dictionary with noise-added STFT.
        """
        if not should_apply_transform():
            return data

        noise = random.choice(self.bg_dataset)['stft']
        percentage = random.uniform(0, self.max_percentage)
        data['stft'] = data['stft'] * (1 - percentage) + noise * percentage
        return data

class FixSTFTDimension(object):
    """Fix STFT dimensions after stretching or shifting operations.
    
    Pad or truncate the time axis in frequency domain to restore original dimension.
    Applied after stretching, time shifting, or other operations that change STFT shape.
    """

    def __call__(self, data):
        """Restore STFT to original time dimension.
        
        Args:
            data (dict): Dictionary containing 'stft' and 'stft_shape' keys.
            
        Returns:
            dict: Updated dictionary with fixed STFT dimensions.
        """
        stft = data['stft']
        t_len = stft.shape[1]
        orig_t_len = data['stft_shape'][1]
        if t_len > orig_t_len:
            stft = stft[:, 0:orig_t_len]
        elif t_len < orig_t_len:
            stft = np.pad(stft, ((0, 0), (0, orig_t_len - t_len)), "constant")

        data['stft'] = stft
        return data

class ToMelSpectrogramFromSTFT(object):
    """Create mel spectrogram from Short-Time Fourier Transform (STFT).
    
    Converts STFT to mel spectrogram using mel filter bank.
    
    Args:
        n_mels (int): Number of mel frequency bands. Default is 32.
    """

    def __init__(self, n_mels=32):
        """Initialize the ToMelSpectrogramFromSTFT transform.
        
        Args:
            n_mels (int): Number of mel frequency bands.
        """
        self.n_mels = n_mels

    def __call__(self, data):
        """Convert STFT to mel spectrogram.
        
        Args:
            data (dict): Dictionary containing 'stft', 'sample_rate', and 'n_fft' keys.
            
        Returns:
            dict: Updated dictionary with 'mel_spectrogram' key.
        """
        stft = data['stft']
        sample_rate = data['sample_rate']
        n_fft = data['n_fft']
        mel_basis = librosa.filters.mel(sample_rate, n_fft, self.n_mels)
        s = np.dot(mel_basis, np.abs(stft) ** 2.0)
        data['mel_spectrogram'] = librosa.power_to_db(s, ref=np.max)
        return data

class DeleteSTFT(object):
    """Remove STFT from data dictionary.
    
    PyTorch doesn't support complex numbers directly, so this transform removes
    the STFT after computing the mel spectrogram.
    """

    def __call__(self, data):
        """Delete STFT from data dictionary.
        
        Args:
            data (dict): Dictionary containing 'stft' key.
            
        Returns:
            dict: Updated dictionary with 'stft' key removed.
        """
        del data['stft']
        return data

class AudioFromSTFT(object):
    """Inverse Short-Time Fourier Transform (ISTFT).
    
    Convert STFT back to audio samples.
    """

    def __call__(self, data):
        """Reconstruct audio from STFT.
        
        Args:
            data (dict): Dictionary containing 'stft' and 'samples' keys.
            
        Returns:
            dict: Updated dictionary with 'istft_samples' key.
        """
        stft = data['stft']
        data['istft_samples'] = librosa.core.istft(stft, dtype=data['samples'].dtype)
        return data
