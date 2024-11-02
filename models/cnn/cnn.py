import torch.nn as nn
import torch.nn.functional as F

class CNN(nn.Module):
    def __init__(self, task='classification', num_classes=4, num_conv_layers=3, dropout=0.5):
        super(CNN, self).__init__()
        self.task = task
        self.num_conv_layers = num_conv_layers
        
        in_channels = 1  
        out_channels_list = [32, 64, 128, 256, 512][:num_conv_layers]
        
        self.conv_layers = nn.ModuleList()
        for out_channels in out_channels_list:
            self.conv_layers.append(nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=3, padding=1))
            in_channels = out_channels
        
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.fc1 = nn.Linear(1, 256)
        self.fc2 = nn.Linear(256, 64)
        self.dropout = nn.Dropout(dropout)
        
        if self.task == 'classification':
            self.fc3 = nn.Linear(64, num_classes)
        elif self.task == 'regression':
            self.fc3 = nn.Linear(64, 1)

    def forward(self, x, return_feature_maps=False):
        feature_maps = []
        
        for conv_layer in self.conv_layers:
            x = F.relu(conv_layer(x))
            x = self.pool(x)
            
            if return_feature_maps:
                feature_maps.append(x.clone().detach())
        
        x = x.view(x.size(0), -1)
        
        if not hasattr(self, '_fc1_input_size'):
            self.fc1 = nn.Linear(x.size(1), 256)
            self._fc1_input_size = True
        
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        
        if self.task == 'classification':
            x = self.fc3(x)
        elif self.task == 'regression':
            x = self.fc3(x)
        
        if return_feature_maps:
            return feature_maps
        else:
            return x
