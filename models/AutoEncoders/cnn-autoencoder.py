import torch.nn as nn

class CnnAutoencoder(nn.Module):
    def __init__(self, kernel_size=5, num_filters=(16, 32, 64)):
        super(CnnAutoencoder, self).__init__()
        
        self.kernel_size = kernel_size
        self.num_filters = num_filters
        
        self.encoder = nn.Sequential(
            nn.Conv2d(1, self.num_filters[0], kernel_size=self.kernel_size, stride=2, padding=(self.kernel_size - 1)//2),
            nn.ReLU(),
            nn.Conv2d(self.num_filters[0], self.num_filters[1], kernel_size=self.kernel_size, stride=2, padding=(self.kernel_size - 1)//2),
            nn.ReLU(),
            nn.Conv2d(self.num_filters[1], self.num_filters[2], kernel_size=self.kernel_size, padding=(self.kernel_size - 1)//2),
            nn.ReLU()
        )
        
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(self.num_filters[2], self.num_filters[1], kernel_size=self.kernel_size, padding=(self.kernel_size - 1)//2),
            nn.ReLU(),
            nn.ConvTranspose2d(self.num_filters[1], self.num_filters[0], kernel_size=self.kernel_size, stride=2, padding=(self.kernel_size - 1)//2, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(self.num_filters[0], 1, kernel_size=self.kernel_size, stride=2, padding=(self.kernel_size - 1)//2, output_padding=1),
            nn.Sigmoid()
        )
        
    def encode(self, x):
        return self.encoder(x)
    
    def decode(self, x):
        return self.decoder(x)
    
    def forward(self, x):
        x = self.encode(x)
        x = self.decode(x)
        return x