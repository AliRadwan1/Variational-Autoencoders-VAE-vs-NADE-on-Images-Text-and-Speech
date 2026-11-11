import torch
import torch.nn as nn
import torch.nn.functional as F

class VAE(nn.Module):
    def __init__(self, input_size: int = 784,  latent_dim: int = 16) -> None:
        super().__init__()
        
        self.latent_dim = latent_dim
        
        # Encoder base
        self.encoder_base = nn.Sequential(
            nn.Linear(input_size, 400),
            nn.ReLU(),
            nn.Linear(400, 200),
            nn.ReLU()
        )
        
        # Two separate heads for distribution parameters
        self.mu = nn.Linear(200, self.latent_dim)
        self.logvar = nn.Linear(200, self.latent_dim)
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(self.latent_dim, 200),
            nn.ReLU(),
            nn.Linear(200, 400),
            nn.ReLU(),
            nn.Linear(400, input_size),
            nn.Sigmoid()
        )
    
    def encoder(self, x):
        h = self.encoder_base(x)
        mu = self.mu(h)
        logvar = self.logvar(h)
        return mu, logvar
    
    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        # 1. Calculate standard deviation (std) from logvar
        std = torch.exp(0.5 * logvar)
        # 2. Sample random noise (eps) with the same shape and type as std
        eps = torch.randn_like(std)
        # 3. Return z = mu + std * eps
        return mu + std * eps
    
    def forward(self, x):
        batch_size = x.size(0)
        x_flat = x.view(batch_size, -1)
        
        mu, logvar = self.encoder(x_flat)
        z = self.reparameterize(mu, logvar)
        reconstructed = self.decoder(z)
        
        return reconstructed, mu, logvar
    
    def sample(self, num_samples: int) -> torch.Tensor:
        device = next(self.parameters()).device
        
        z = torch.randn(num_samples, self.latent_dim, device= device)
        samples = self.decoder(z)
        
        return samples
    
    def vae_loss(self, reconstructed, x, mu, logvar):
        reconstruction_loss = F.binary_cross_entropy(reconstructed, x, reduction='sum')
        KL_loss = -0.5 * torch.sum(1 + logvar - mu**2 - torch.exp(logvar))
        
        return reconstruction_loss + KL_loss
    
if __name__ == '__main__':
    # Instantiate model
    model = VAE(input_size=784, latent_dim=16)
    
    # Pass dummy batch of 8 vectors through the forward pass
    dummy_x = torch.rand(8, 784)
    recon, mu, logvar = model(dummy_x)
    
    # Calculate loss & generate samples
    loss = model.vae_loss(recon, dummy_x, mu, logvar)
    samples = model.sample(16)
    
    print(f"✅ Output Shape: {recon.shape}")   # Expected: (8, 784)
    print(f"✅ Total Loss: {loss.item():.2f}")
    print(f"✅ Samples Shape: {samples.shape}") # Expected: (16, 784)