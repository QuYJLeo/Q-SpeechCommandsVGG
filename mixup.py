#!/usr/bin/env python
"""
Simple implementation for mixup. The loss and onehot functions origin from: https://github.com/moskomule/mixup.pytorch
Hongyi Zhang, Moustapha Cisse, Yann N. Dauphin, David Lopez-Paz: mixup: Beyond Empirical Risk Minimization
https://arxiv.org/abs/1710.09412
"""

__all__ = [ 'mixup_cross_entropy_loss', 'mixup' ]

import numpy as np
import torch
from torch.autograd import Variable

def mixup_cross_entropy_loss(input, target, size_average=True):
    """Compute cross-entropy loss for mixup training.
    
    Origin: https://github.com/moskomule/mixup.pytorch
    
    In PyTorch's cross entropy, targets are expected to be labels.
    To predict probabilities with mixup, this loss function is needed.
    
    loss(p, q) = -\sum_i q_i * log(p_i)
    
    Args:
        input (torch.Tensor): Input logits.
        target (torch.Tensor): Target probabilities (one-hot encoded or mixed).
        size_average (bool): Whether to average the loss. Default is True.
        
    Returns:
        torch.Tensor: Computed loss value.
    """
    assert input.size() == target.size()
    assert isinstance(input, Variable) and isinstance(target, Variable)
    input = torch.log(torch.nn.functional.softmax(input, dim=1).clamp(1e-5, 1))
    loss = -torch.sum(input * target)
    return loss / input.size()[0] if size_average else loss

def onehot(targets, num_classes):
    """Convert index tensor to one-hot encoded tensor.
    
    Origin: https://github.com/moskomule/mixup.pytorch
    
    Args:
        targets (torch.LongTensor): Index tensor containing class labels.
        num_classes (int): Number of classes.
        
    Returns:
        torch.Tensor: One-hot encoded tensor.
    """
    assert isinstance(targets, torch.LongTensor)
    return torch.zeros(targets.size()[0], num_classes).scatter_(1, targets.view(-1, 1), 1)

def mixup(inputs, targets, num_classes, alpha=2):
    """Apply mixup augmentation on input data.
    
    Mixup is a data augmentation technique that linearly interpolates
    between pairs of samples and their labels.
    
    Args:
        inputs (torch.Tensor): Input tensor of shape (batch, channels, height, width).
        targets (torch.LongTensor): Target labels.
        num_classes (int): Number of classes.
        alpha (float): Beta distribution parameter. Default is 2.
        
    Returns:
        tuple: (mixed_inputs, mixed_targets)
    """
    s = inputs.size()[0]
    weight = torch.Tensor(np.random.beta(alpha, alpha, s))
    index = np.random.permutation(s)
    x1, x2 = inputs, inputs[index, :, :, :]
    y1, y2 = onehot(targets, num_classes), onehot(targets[index,], num_classes)
    weight = weight.view(s, 1, 1, 1)
    inputs = weight * x1 + (1 - weight) * x2
    weight = weight.view(s, 1)
    targets = weight * y1 + (1 - weight) * y2
    return inputs, targets
