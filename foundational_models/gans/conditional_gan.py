import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.q = nn.Conv2d(channels, channels // 8, 1)
        self.k = nn.Conv2d(channels, channels // 8, 1)
        self.v = nn.Conv2d(channels, channels, 1)
        self.gamma = nn.Parameter(torch.zeros(1))
        self.last_attn = None          # (B, 1024, 1024), used for the XAI maps

    def forward(self, x):
        q = self.q(x).flatten(2).transpose(1, 2)
        attn = torch.softmax(q @ self.k(x).flatten(2) / q.size(-1) ** 0.5, dim=-1)
        self.last_attn = attn.detach()
        return x + self.gamma * (self.v(x).flatten(2) @ attn.transpose(1, 2)).view_as(x)


class CGANGenerator(nn.Module):
    def __init__(self, latent_dim=128, data_shape=(3, 128, 128), num_classes=5, base_channels=64):
        super().__init__()
        self.latent_dim = latent_dim
        self.num_classes = num_classes
        c = base_channels
        self.fc = nn.Sequential(
            nn.Linear(latent_dim + num_classes, c * 8 * 4 * 4, bias=False),
            nn.BatchNorm1d(c * 8 * 4 * 4),
            nn.ReLU(inplace=True),
        )
        self.conv_net = nn.Sequential(
            nn.ConvTranspose2d(c * 8, c * 4, 4, 2, 1, bias=False), nn.BatchNorm2d(c * 4), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(c * 4, c * 2, 4, 2, 1, bias=False), nn.BatchNorm2d(c * 2), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(c * 2, c, 4, 2, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(c, c // 2, 4, 2, 1, bias=False), nn.BatchNorm2d(c // 2), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(c // 2, data_shape[0], 4, 2, 1, bias=False), nn.Tanh(),
        )
        self.attn = SelfAttention(c)

    def forward(self, noise, labels):
        y = F.one_hot(labels.long(), num_classes=self.num_classes).float()
        x = self.fc(torch.cat((noise, y), dim=1)).view(noise.size(0), -1, 4, 4)
        x = self.attn(self.conv_net[:9](x))      # attention at 32x32
        return self.conv_net[9:](x)


class CGANDiscriminator(nn.Module):
    def __init__(self, num_classes=5, data_shape=(3, 128, 128), base_channels=64):
        super().__init__()
        self.num_classes = num_classes
        c = base_channels

        def down(i, o):
            return [nn.Conv2d(i, o, 4, 2, 1, bias=False), nn.BatchNorm2d(o), nn.LeakyReLU(0.2, inplace=True)]

        self.net = nn.Sequential(
            nn.Conv2d(data_shape[0] + num_classes, c // 2, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            *down(c // 2, c), *down(c, c * 2), *down(c * 2, c * 4), *down(c * 4, c * 8),
            nn.Conv2d(c * 8, 1, 4, 1, 0, bias=False),
        )
        self.attn = SelfAttention(c)

    def forward(self, x, labels):
        y = F.one_hot(labels.long(), num_classes=self.num_classes).float() if labels.dim() == 1 else labels.float()
        y_map = y[:, :, None, None].expand(-1, -1, x.size(2), x.size(3))
        h = self.attn(self.net[:5](torch.cat((x, y_map), dim=1)))   # attention at 32x32
        return self.net[5:](h).view(x.size(0), 1)


class cGAN(nn.Module):
    def __init__(self, data_shape=(3, 128, 128), num_classes=5, latent_dim=128,
                 hidden_dim=64, output_activation="tanh", lr=2e-4, device="cuda"):
        super().__init__()
        self.data_shape = data_shape
        self.num_classes = num_classes
        self.latent_dim = latent_dim
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.G = CGANGenerator(latent_dim, data_shape, num_classes, hidden_dim).to(self.device)
        self.D = CGANDiscriminator(num_classes, data_shape, hidden_dim).to(self.device)
        self.opt_G = torch.optim.Adam(self.G.parameters(), lr=lr, betas=(0.5, 0.999))
        self.opt_D = torch.optim.Adam(self.D.parameters(), lr=lr, betas=(0.5, 0.999))
        self.criterion = nn.BCEWithLogitsLoss()

    def train_step(self, real_x, labels):
        real_x, labels = real_x.to(self.device), labels.to(self.device)
        b = real_x.size(0)
        noise = torch.randn(b, self.latent_dim, device=self.device)
        ones = torch.ones(b, 1, device=self.device)
        zeros = torch.zeros(b, 1, device=self.device)

        # One generator pass serves both updates: G does not change during the D step
        fake_x = self.G(noise, labels)

        self.opt_D.zero_grad(set_to_none=True)
        loss_D = (self.criterion(self.D(real_x, labels), ones * 0.9)
                  + self.criterion(self.D(fake_x.detach(), labels), zeros))
        loss_D.backward()
        self.opt_D.step()

        self.opt_G.zero_grad(set_to_none=True)
        self.D.requires_grad_(False)          # no gradients needed for D's weights here
        try:
            loss_G = self.criterion(self.D(fake_x, labels), ones)
            loss_G.backward()
            self.opt_G.step()
        finally:
            self.D.requires_grad_(True)
        return {"loss_D": loss_D.item(), "loss_G": loss_G.item()}

    @torch.no_grad()
    def generate(self, labels, noise=None):
        labels = labels.to(self.device)
        if noise is None:
            noise = torch.randn(labels.size(0), self.latent_dim, device=self.device)
        was_training = self.G.training
        self.G.eval()
        try:
            return self.G(noise.to(self.device), labels)
        finally:
            self.G.train(was_training)
