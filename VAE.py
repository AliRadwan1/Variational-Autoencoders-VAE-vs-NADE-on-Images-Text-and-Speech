import torch
import torch.nn as nn
import torch.nn.functional as F

class VAE(nn.Module):
    """
    Variational Autoencoder (VAE) for binary vector data (784-dimensional).

    Architecture:
        - Encoder: 784 -> 400 -> 200 -> (mu, logvar)
        - Latent Space: Reparameterization trick (z = mu + std * eps)
        - Decoder: latent_dim -> 200 -> 400 -> 784 (Sigmoid output)
    """

    def __init__(self, input_size: int = 784, latent_dim: int = 16) -> None:
        """
        Initializes the VAE model layers and parameters.

        Args:
            input_size (int): Dimension of input features (default: 784).
            latent_dim (int): Dimension of latent space z (default: 16).
        """
        super().__init__()
        
        self.latent_dim = latent_dim
        
        # Encoder base: Shared hidden representations (784 -> 400 -> 200)
        self.encoder_base = nn.Sequential(
            nn.Linear(input_size, 400),
            nn.ReLU(),
            nn.Linear(400, 200),
            nn.ReLU()
        )
        
        # Latent heads: Output mean (mu) and log-variance (logvar) of N(mu, sigma^2)
        self.mu = nn.Linear(200, self.latent_dim)
        self.logvar = nn.Linear(200, self.latent_dim)
        
        # Decoder network: Maps latent vector z back to feature space (16 -> 200 -> 400 -> 784)
        self.decoder = nn.Sequential(
            nn.Linear(self.latent_dim, 200),
            nn.ReLU(),
            nn.Linear(200, 400),
            nn.ReLU(),
            nn.Linear(400, input_size),
            nn.Sigmoid()  # Ensures output values represent probabilities in [0, 1]
        )
    
    def encoder(self, x: torch.Tensor):
        """
        Passes input through encoder base to compute distribution parameters (mu, logvar).

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, input_size).

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Latent mean and log-variance tensors.
        """
        h = self.encoder_base(x)
        return self.mu(h), self.logvar(h)
    
    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        Applies the reparameterization trick: z = mu + std * eps, where eps ~ N(0, I).

        Allows gradients to backpropagate through the stochastic latent sampling step.

        Args:
            mu (torch.Tensor): Latent mean vector.
            logvar (torch.Tensor): Latent log-variance vector.

        Returns:
            torch.Tensor: Sampled latent representation z.
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)  # Sample standard normal Gaussian noise
        return mu + std * eps
    
    def forward(self, x: torch.Tensor):
        """
        Executes full forward pass: Encode -> Reparameterize -> Decode.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, input_size) or (batch_size, 1, 28, 28).

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]: Reconstructed output, mu, and logvar.
        """
        batch_size = x.size(0)
        x_flat = x.view(batch_size, -1)  # Flatten to (batch_size, 784)
        
        mu, logvar = self.encoder(x_flat)
        z = self.reparameterize(mu, logvar)
        reconstructed = self.decoder(z)
        
        return reconstructed, mu, logvar
    
    def sample(self, num_samples: int) -> torch.Tensor:
        """
        Generates new synthetic samples by decoding noise vectors sampled from prior N(0, I).

        Args:
            num_samples (int): Number of synthetic samples to generate.

        Returns:
            torch.Tensor: Generated samples of shape (num_samples, input_size).
        """
        device = next(self.parameters()).device
        z = torch.randn(num_samples, self.latent_dim, device=device)
        return self.decoder(z)
    
    def vae_loss(self, reconstructed: torch.Tensor, x: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor):
        """
        Calculates total VAE loss (Negative ELBO): Reconstruction Loss (BCE) + KL Divergence.

        Args:
            reconstructed (torch.Tensor): Reconstructed output probabilities of shape (batch_size, input_size).
            x (torch.Tensor): Ground truth target tensor of shape (batch_size, input_size).
            mu (torch.Tensor): Latent mean vector.
            logvar (torch.Tensor): Latent log-variance vector.

        Returns:
            torch.Tensor: Total loss summed over features and batch.
        """
        # Summed Binary Cross-Entropy loss over all 784 features
        bce = F.binary_cross_entropy(reconstructed, x.view(x.size(0), -1), reduction='sum')
        
        # Analytical KL Divergence: -0.5 * sum(1 + logvar - mu^2 - exp(logvar))
        kl = -0.5 * torch.sum(1 + logvar - mu**2 - torch.exp(logvar))
        
        return bce + kl

if __name__ == '__main__':
    # Verification test run
    model = VAE(input_size=784, latent_dim=16)
    dummy_x = torch.rand(8, 784)  # Ground truth values in range [0, 1]
    
    recon, mu, logvar = model(dummy_x)
    loss = model.vae_loss(recon, dummy_x, mu, logvar)
    samples = model.sample(16)
    
    print(f"✅ Output Shape: {recon.shape}")
    print(f"✅ Total Loss: {loss.item():.2f}")
    print(f"✅ Samples Shape: {samples.shape}")