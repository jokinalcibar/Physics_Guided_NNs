#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 9/21/24 at 11:00:13

@author: jalcibar
"""

import torch
# from scipy.integrate import odeint
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torch import nn
## Import the Adjoint Method (ODE Solver)
from torchdiffeq import odeint_adjoint as odeint
from tqdm import tqdm



def norm(dim):
    return nn.BatchNorm2d(dim)


def conv3x3(in_feats, out_feats, stride=1):
    return nn.Conv2d(in_feats, out_feats, kernel_size=3, stride=stride, padding=1, bias=False)


def conv1x1(in_feats, out_feats, stride=1):
    return nn.Conv2d(in_feats, out_feats, kernel_size=1, stride=stride, bias=False)


class Flatten(nn.Module):
    def forward(self, x):
        return x.view(x.size(0), -1)


## Normal Residual Block Example

class ResBlock(nn.Module):

    # init a block - Convolve, pool, activate, repeat
    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(ResBlock, self).__init__()
        self.norm1 = norm(inplanes)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.norm2 = norm(planes)
        self.conv2 = conv3x3(planes, planes)

    # Forward pass - pass output of one layer to the input of the next
    def forward(self, x):
        shortcut = x
        out = self.relu(self.norm1(x))
        out = self.conv1(out)
        out = self.norm2(out)
        out = self.relu(out)
        out = self.conv2(out)

        if self.downsample is not None:
            shortcut = self.downsample(x)

        return out + shortcut


## Ordinary Differential Equation Definition

class ODEfunc(nn.Module):

    # init ODE variables
    def __init__(self, dim):
        super(ODEfunc, self).__init__()
        self.norm1 = norm(dim)
        self.relu = nn.ReLU(inplace=True)
        self.conv1 = conv3x3(dim, dim)
        self.norm2 = norm(dim)
        self.conv2 = conv3x3(dim, dim)
        self.norm3 = norm(dim)
        self.nfe = 0

    # init ODE operations
    def forward(self, t, x):
        # nfe = number of function evaluations per timestep
        self.nfe += 1
        out = self.norm1(x)
        out = self.relu(out)
        out = self.conv1(out)
        out = self.norm2(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.norm3(out)
        return out


## ODE block
class ODEBlock(nn.Module):

    # initialized as an ODE Function
    # count the time
    def __init__(self, odefunc):
        super(ODEBlock, self).__init__()
        self.odefunc = odefunc
        self.integration_time = torch.tensor([0, 1]).float()

    # foorward pass
    # input the ODE function and input data into the ODE Solver (adjoint method)
    # to compute a forward pass
    def forward(self, x):
        self.integration_time = self.integration_time.type_as(x)
        out = odeint(self.odefunc, x, self.integration_time, rtol=tol, atol=tol)
        return out[1]

    @property
    def nfe(self):
        return self.odefunc.nfe

    @nfe.setter
    def nfe(self, value):
        self.odefunc.nfe = value


# def data_gen():
#     # This function should be implemented to generate your data
#     # For now, we'll just return random tensors
#     return torch.randn(batch_size, 1, 28, 28), torch.randint(0, 10, (batch_size,))


def get_mnist_loaders(batch_size=128, train=True):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    dataset = datasets.MNIST('./data', train=train, download=True, transform=transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=train)

    return loader

## Main Method

if __name__ == '__main__':

    tol = 1e-3
    lr = 0.1
    nepochs = 160
    batch_size = 128

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Add Pooling
    downsampling_layers = [
        nn.Conv2d(1, 64, 3, 1),
        ResBlock(64, 64, stride=2, downsample=conv1x1(64, 64, 2)),
        ResBlock(64, 64, stride=2, downsample=conv1x1(64, 64, 2)),
    ]

    # Initialize the network as 1 ODE Block
    feature_layers = [ODEBlock(ODEfunc(64))]
    # Fully connected Layer at the end
    fc_layers = [norm(64), nn.ReLU(inplace=True), nn.AdaptiveAvgPool2d((1, 1)), Flatten(), nn.Linear(64, 10)]

    # The Model consists of an ODE Block, pooling, and a fully connected block at the end
    model = nn.Sequential(*downsampling_layers, *feature_layers, *fc_layers).to(device)

    # Declare Gradient Descent Optimizer
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    criterion = nn.CrossEntropyLoss()

    train_loader = get_mnist_loaders(batch_size=batch_size, train=True)

    # Training Loop
    for epoch in tqdm(range(nepochs), desc="Epochs"):
        model.train()
        epoch_loss = 0.0
        for x, y in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{nepochs}", leave=False):
            optimizer.zero_grad()
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(train_loader)
        print(f"Epoch {epoch + 1}/{nepochs}, Average Loss: {avg_loss:.4f}")
