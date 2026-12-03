"""Original VGG-13 (configuration B) and the 28x28 / 36-class adaptation."""

import torch
import torch.nn as nn
import torch.nn.functional as F

CLASSES = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


class VGG13(nn.Module):
    """Faithful configuration B: 224x224 input, 5 pooling stages, 1000 classes."""

    def __init__(self, channels=3, num_classes=1000):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, 64, 3, padding=1)
        self.conv2 = nn.Conv2d(64, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.conv4 = nn.Conv2d(128, 128, 3, padding=1)
        self.conv5 = nn.Conv2d(128, 256, 3, padding=1)
        self.conv6 = nn.Conv2d(256, 256, 3, padding=1)
        self.conv7 = nn.Conv2d(256, 512, 3, padding=1)
        self.conv8 = nn.Conv2d(512, 512, 3, padding=1)
        self.conv9 = nn.Conv2d(512, 512, 3, padding=1)
        self.conv10 = nn.Conv2d(512, 512, 3, padding=1)
        self.fc1 = nn.Linear(512 * 7 * 7, 4096)
        self.fc2 = nn.Linear(4096, 4096)
        self.fc3 = nn.Linear(4096, num_classes)
        self.pool = nn.MaxPool2d(2, stride=2)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):                              # B x C x 224 x 224
        x = self.pool(F.relu(self.conv2(F.relu(self.conv1(x)))))    # 64  x 112
        x = self.pool(F.relu(self.conv4(F.relu(self.conv3(x)))))    # 128 x 56
        x = self.pool(F.relu(self.conv6(F.relu(self.conv5(x)))))    # 256 x 28
        x = self.pool(F.relu(self.conv8(F.relu(self.conv7(x)))))    # 512 x 14
        x = self.pool(F.relu(self.conv10(F.relu(self.conv9(x)))))   # 512 x 7
        x = torch.flatten(x, 1)
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.dropout(F.relu(self.fc2(x)))
        return self.fc3(x)


class VGG13Small(nn.Module):
    """Same 10 convolutions, 3 pooling stages instead of 5, 256-wide classifier."""

    def __init__(self, channels=1, num_classes=36):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, 64, 3, padding=1)
        self.conv2 = nn.Conv2d(64, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.conv4 = nn.Conv2d(128, 128, 3, padding=1)
        self.conv5 = nn.Conv2d(128, 256, 3, padding=1)
        self.conv6 = nn.Conv2d(256, 256, 3, padding=1)
        self.conv7 = nn.Conv2d(256, 512, 3, padding=1)
        self.conv8 = nn.Conv2d(512, 512, 3, padding=1)
        self.conv9 = nn.Conv2d(512, 512, 3, padding=1)
        self.conv10 = nn.Conv2d(512, 512, 3, padding=1)
        self.fc1 = nn.Linear(512 * 3 * 3, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, num_classes)
        self.pool = nn.MaxPool2d(2, stride=2)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):                              # B x 1 x 28 x 28
        x = self.pool(F.relu(self.conv2(F.relu(self.conv1(x)))))    # 64  x 14
        x = self.pool(F.relu(self.conv4(F.relu(self.conv3(x)))))    # 128 x 7
        x = self.pool(F.relu(self.conv6(F.relu(self.conv5(x)))))    # 256 x 3
        x = F.relu(self.conv8(F.relu(self.conv7(x))))               # 512 x 3
        x = F.relu(self.conv10(F.relu(self.conv9(x))))              # 512 x 3
        x = torch.flatten(x, 1)                                     # 4608
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.dropout(F.relu(self.fc2(x)))
        return self.fc3(x)
