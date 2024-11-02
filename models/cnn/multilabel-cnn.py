import torch
import torch.nn as nn

class MultiLabelCNN(nn.Module):
    def __init__(self, num_classes=33, num_layers=3, dropout_rate=0.5):
        super(MultiLabelCNN, self).__init__()
        self.num_classes = num_classes
        self.num_layers = num_layers

        self.conv = nn.ModuleList()
        self.conv.append(nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, stride=2, padding=1))
        for i in range(1, self.num_layers):
            self.conv.append(nn.Conv2d(in_channels=2**(i+4), out_channels=2**(i+5), kernel_size=3, stride=2, padding=1))

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.relu = nn.ReLU()
        self.fc1 = None
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, num_classes)
        
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        if self.fc1 is None:
            inp = torch.zeros(1, *x.shape[1:]).to(x.device)
            with torch.no_grad():
                output = self.pool(self.relu(self.conv[0](inp)))
                for i in range(1, self.num_layers):
                    output = self.pool(self.relu(self.conv[i](output)))
            flattened_size = output.view(-1).shape[0]
            self.fc1 = nn.Linear(flattened_size, 128).to(x.device)

        for i in range(self.num_layers):
            x = self.pool(self.relu(self.conv[i](x)))

        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))

        x = self.dropout(x)

        x = self.relu(self.fc2(x))
        x = self.fc3(x)

        return x
