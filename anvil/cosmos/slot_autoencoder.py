"""
Slot-Based Autoencoder for COSMOS
Implements entity extraction and slot attention mechanism
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Dict, Optional, List


class SlotAttention(nn.Module):
    """Slot Attention mechanism from 'Object-Centric Learning with Slot Attention'"""
    
    def __init__(self, 
                 num_slots: int,
                 slot_dim: int, 
                 input_dim: int,
                 num_iterations: int = 3,
                 hidden_dim: int = 128):
        super().__init__()
        
        self.num_slots = num_slots
        self.slot_dim = slot_dim
        self.num_iterations = num_iterations
        self.scale = slot_dim ** -0.5
        
        # Slot initialization
        self.slot_mu = nn.Parameter(torch.randn(1, 1, slot_dim))
        self.slot_log_sigma = nn.Parameter(torch.zeros(1, 1, slot_dim))
        
        # Linear projections
        self.to_q = nn.Linear(slot_dim, slot_dim, bias=False)
        self.to_k = nn.Linear(input_dim, slot_dim, bias=False)
        self.to_v = nn.Linear(input_dim, slot_dim, bias=False)
        
        # Slot update MLP
        self.slot_mlp = nn.Sequential(
            nn.LayerNorm(slot_dim),
            nn.Linear(slot_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, slot_dim)
        )
        
        self.norm_input = nn.LayerNorm(input_dim)
        self.norm_slots = nn.LayerNorm(slot_dim)
        
    def forward(self, inputs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            inputs: [batch_size, num_inputs, input_dim]
        Returns:
            slots: [batch_size, num_slots, slot_dim]
            attn: [batch_size, num_slots, num_inputs]
        """
        batch_size, num_inputs, input_dim = inputs.shape
        
        # Initialize slots
        mu = self.slot_mu.expand(batch_size, self.num_slots, -1)
        sigma = self.slot_log_sigma.exp().expand(batch_size, self.num_slots, -1)
        slots = torch.normal(mu, sigma)
        
        # Normalize inputs
        inputs = self.norm_input(inputs)
        k = self.to_k(inputs)  # [batch_size, num_inputs, slot_dim]
        v = self.to_v(inputs)  # [batch_size, num_inputs, slot_dim]
        
        # Iterative attention
        for _ in range(self.num_iterations):
            slots_prev = slots
            slots = self.norm_slots(slots)
            
            # Attention
            q = self.to_q(slots)  # [batch_size, num_slots, slot_dim]
            
            # Compute attention weights
            attn_logits = torch.einsum('bsd,bnd->bsn', q, k) * self.scale
            attn = F.softmax(attn_logits, dim=-1)  # [batch_size, num_slots, num_inputs]
            
            # Apply attention to get slot updates
            attn_normed = attn / (attn.sum(dim=1, keepdim=True) + 1e-8)
            updates = torch.einsum('bsn,bnd->bsd', attn_normed, v)
            
            # Update slots
            slots = slots_prev + self.slot_mlp(updates)
        
        return slots, attn


class EntityExtractor(nn.Module):
    """Entity extraction using ResNet-18 backbone"""
    
    def __init__(self, 
                 input_channels: int = 3,
                 feature_dim: int = 512):
        super().__init__()
        
        # Simple CNN backbone (ResNet-18 style)
        self.backbone = nn.Sequential(
            # Initial conv
            nn.Conv2d(input_channels, 64, 7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(3, stride=2, padding=1),
            
            # ResBlock 1
            self._make_resblock(64, 64, 2),
            
            # ResBlock 2  
            self._make_resblock(64, 128, 2),
            
            # ResBlock 3
            self._make_resblock(128, 256, 2),
            
            # ResBlock 4
            self._make_resblock(256, feature_dim, 2),
            
            # Global average pooling
            nn.AdaptiveAvgPool2d(1)
        )
        
        self.feature_dim = feature_dim
        
    def _make_resblock(self, in_channels, out_channels, num_blocks):
        """Create a residual block"""
        layers = []
        
        # First block with potential downsampling
        stride = 2 if in_channels != out_channels else 1
        layers.append(self._basic_block(in_channels, out_channels, stride))
        
        # Additional blocks
        for _ in range(num_blocks - 1):
            layers.append(self._basic_block(out_channels, out_channels, 1))
            
        return nn.Sequential(*layers)
    
    def _basic_block(self, in_channels, out_channels, stride):
        """Basic residual block"""
        downsample = None
        if stride != 1 or in_channels != out_channels:
            downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride),
                nn.BatchNorm2d(out_channels)
            )
        
        return BasicBlock(in_channels, out_channels, stride, downsample)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch_size, channels, height, width]
        Returns:
            features: [batch_size, feature_dim]
        """
        features = self.backbone(x)
        return features.flatten(1)


class BasicBlock(nn.Module):
    """Basic residual block"""
    
    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super().__init__()
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = downsample
        
    def forward(self, x):
        residual = x
        
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        
        if self.downsample:
            residual = self.downsample(x)
            
        out += residual
        return F.relu(out)


class SpatialDecoder(nn.Module):
    """Spatial decoder for image reconstruction"""
    
    def __init__(self,
                 slot_dim: int,
                 output_channels: int = 3,
                 output_size: int = 64):
        super().__init__()
        
        self.slot_dim = slot_dim
        self.output_size = output_size
        
        # Position encoding
        self.register_buffer('pos_embed', self._build_position_encoding(output_size))
        
        # Decoder network
        hidden_dim = 128
        self.decoder = nn.Sequential(
            nn.Linear(slot_dim + 2, hidden_dim),  # +2 for position
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_channels + 1)  # +1 for alpha mask
        )
        
    def _build_position_encoding(self, size: int) -> torch.Tensor:
        """Build 2D position encoding"""
        y_pos = torch.linspace(-1, 1, size).view(-1, 1).repeat(1, size)
        x_pos = torch.linspace(-1, 1, size).view(1, -1).repeat(size, 1)
        pos_embed = torch.stack([x_pos, y_pos], dim=0)  # [2, size, size]
        return pos_embed
    
    def forward(self, slots: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            slots: [batch_size, num_slots, slot_dim]
        Returns:
            reconstruction: [batch_size, output_channels, height, width]
            masks: [batch_size, num_slots, height, width]
        """
        batch_size, num_slots, slot_dim = slots.shape
        height, width = self.output_size, self.output_size
        
        # Expand position encoding
        pos_embed = self.pos_embed.unsqueeze(0).repeat(batch_size, 1, 1, 1)  # [B, 2, H, W]
        pos_embed = pos_embed.view(batch_size, 2, -1).permute(0, 2, 1)  # [B, H*W, 2]
        
        # Expand slots for each pixel
        slots_expanded = slots.unsqueeze(2).repeat(1, 1, height * width, 1)  # [B, num_slots, H*W, slot_dim]
        
        # Combine slots with position
        pos_expanded = pos_embed.unsqueeze(1).repeat(1, num_slots, 1, 1)  # [B, num_slots, H*W, 2]
        slot_pos = torch.cat([slots_expanded, pos_expanded], dim=-1)  # [B, num_slots, H*W, slot_dim+2]
        
        # Decode
        decoded = self.decoder(slot_pos)  # [B, num_slots, H*W, output_channels+1]
        
        # Split into RGB and alpha
        rgb = decoded[..., :-1]  # [B, num_slots, H*W, output_channels]
        alpha_logits = decoded[..., -1:]  # [B, num_slots, H*W, 1]
        
        # Apply softmax to alpha across slots
        alpha = F.softmax(alpha_logits, dim=1)  # [B, num_slots, H*W, 1]
        
        # Composite final image
        rgb = rgb.view(batch_size, num_slots, height, width, -1)
        alpha = alpha.view(batch_size, num_slots, height, width, 1)
        
        reconstruction = (rgb * alpha).sum(dim=1).permute(0, 3, 1, 2)  # [B, C, H, W]
        masks = alpha.squeeze(-1)  # [B, num_slots, H, W]
        
        return reconstruction, masks


class SlotAttentionAutoencoder(nn.Module):
    """Complete Slot Attention Autoencoder"""
    
    def __init__(self,
                 num_slots: int = 8,
                 slot_dim: int = 64,
                 input_channels: int = 3,
                 image_size: int = 64,
                 num_iterations: int = 3,
                 hidden_dim: int = 128):
        super().__init__()
        
        self.num_slots = num_slots
        self.slot_dim = slot_dim
        
        # CNN encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(input_channels, 64, 5, padding=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, 5, padding=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, 5, padding=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, 5, padding=2),
            nn.ReLU()
        )
        
        # Position encoding
        self.pos_embed = self._build_grid(image_size)
        
        # Slot attention
        encoder_out_dim = 64 + 4  # CNN features + position
        self.slot_attention = SlotAttention(
            num_slots=num_slots,
            slot_dim=slot_dim,
            input_dim=encoder_out_dim,
            num_iterations=num_iterations,
            hidden_dim=hidden_dim
        )
        
        # Decoder
        self.decoder = SpatialDecoder(
            slot_dim=slot_dim,
            output_channels=input_channels,
            output_size=image_size
        )
        
    def _build_grid(self, size: int) -> torch.Tensor:
        """Build coordinate grid"""
        coords = torch.linspace(-1, 1, size)
        y_grid, x_grid = torch.meshgrid(coords, coords, indexing='ij')
        
        # Add soft position encoding
        sin_x = torch.sin(np.pi * x_grid)
        cos_x = torch.cos(np.pi * x_grid)
        
        grid = torch.stack([x_grid, y_grid, sin_x, cos_x], dim=0)  # [4, H, W]
        return grid
    
    def forward(self, image: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            image: [batch_size, channels, height, width]
        Returns:
            Dictionary with slots, reconstruction, masks, attention
        """
        batch_size = image.shape[0]
        
        # Encode image
        cnn_features = self.encoder(image)  # [B, 64, H, W]
        
        # Add position encoding
        pos_embed = self.pos_embed.to(image.device).unsqueeze(0).repeat(batch_size, 1, 1, 1)
        encoder_out = torch.cat([cnn_features, pos_embed], dim=1)  # [B, 68, H, W]
        
        # Flatten spatial dimensions
        encoder_out = encoder_out.flatten(2).permute(0, 2, 1)  # [B, H*W, 68]
        
        # Apply slot attention
        slots, attention = self.slot_attention(encoder_out)  # [B, num_slots, slot_dim], [B, num_slots, H*W]
        
        # Decode
        reconstruction, masks = self.decoder(slots)
        
        return {
            'slots': slots,
            'reconstruction': reconstruction,
            'masks': masks,
            'attention': attention.view(batch_size, self.num_slots, *image.shape[2:])
        }
    
    def encode(self, image: torch.Tensor) -> torch.Tensor:
        """Encode image to slot representations"""
        with torch.no_grad():
            output = self.forward(image)
            return output['slots']