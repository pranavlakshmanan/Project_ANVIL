"""
Action Attention Mechanism for COSMOS
Implements permutation-equivariant action-slot alignment
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional


class PermutationEquivariantLayer(nn.Module):
    """
    Permutation equivariant layer that processes sets while maintaining equivariance
    """
    
    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 128):
        super().__init__()
        
        # Element-wise processing
        self.element_mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
        
        # Set aggregation
        self.set_mlp = nn.Sequential(
            nn.Linear(output_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch_size, num_elements, input_dim]
        Returns:
            output: [batch_size, num_elements, output_dim]
        """
        # Process each element independently
        element_features = self.element_mlp(x)  # [B, N, output_dim]
        
        # Aggregate across set (sum pooling maintains equivariance)
        set_aggregate = element_features.sum(dim=1, keepdim=True)  # [B, 1, output_dim]
        set_features = self.set_mlp(set_aggregate)  # [B, 1, output_dim]
        
        # Broadcast back to each element
        output = element_features + set_features.expand_as(element_features)
        
        return output


class ActionSlotAttention(nn.Module):
    """
    Action-slot attention mechanism for aligning actions with object slots
    """
    
    def __init__(self,
                 slot_dim: int,
                 action_dim: int,
                 attention_dim: int = 128,
                 num_heads: int = 4):
        super().__init__()
        
        self.slot_dim = slot_dim
        self.action_dim = action_dim
        self.attention_dim = attention_dim
        self.num_heads = num_heads
        self.head_dim = attention_dim // num_heads
        
        assert attention_dim % num_heads == 0
        
        # Action embedding
        self.action_embedding = nn.Sequential(
            nn.Linear(action_dim, attention_dim),
            nn.ReLU(),
            nn.Linear(attention_dim, attention_dim)
        )
        
        # Slot projection
        self.slot_projection = nn.Linear(slot_dim, attention_dim)
        
        # Multi-head attention components
        self.q_projection = nn.Linear(attention_dim, attention_dim)
        self.k_projection = nn.Linear(attention_dim, attention_dim)
        self.v_projection = nn.Linear(attention_dim, attention_dim)
        
        self.output_projection = nn.Linear(attention_dim, attention_dim)
        
        # Normalization
        self.layer_norm = nn.LayerNorm(attention_dim)
        
    def forward(self, 
                slots: torch.Tensor, 
                action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute action-slot attention
        
        Args:
            slots: [batch_size, num_slots, slot_dim]
            action: [batch_size, action_dim] or [batch_size, 1, action_dim]
        Returns:
            attended_slots: [batch_size, num_slots, attention_dim]
            attention_weights: [batch_size, num_slots]
        """
        batch_size, num_slots, _ = slots.shape
        
        # Ensure action has correct shape
        if action.dim() == 2:
            action = action.unsqueeze(1)  # [batch_size, 1, action_dim]
        
        # Embed action and project slots
        action_embedded = self.action_embedding(action)  # [B, 1, attention_dim]
        slots_projected = self.slot_projection(slots)    # [B, num_slots, attention_dim]
        
        # Multi-head attention
        q = self.q_projection(action_embedded)  # [B, 1, attention_dim]
        k = self.k_projection(slots_projected)  # [B, num_slots, attention_dim]
        v = self.v_projection(slots_projected)  # [B, num_slots, attention_dim]
        
        # Reshape for multi-head attention
        q = q.view(batch_size, 1, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, num_slots, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, num_slots, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Attention computation
        scale = self.head_dim ** -0.5
        attention_scores = torch.matmul(q, k.transpose(-2, -1)) * scale  # [B, num_heads, 1, num_slots]
        attention_weights = F.softmax(attention_scores, dim=-1)
        
        # Apply attention
        attended = torch.matmul(attention_weights, v)  # [B, num_heads, 1, head_dim]
        
        # Reshape and project
        attended = attended.transpose(1, 2).contiguous().view(batch_size, 1, self.attention_dim)
        attended = self.output_projection(attended)  # [B, 1, attention_dim]
        
        # Broadcast to all slots with residual connection
        attended_slots = slots_projected + attended.expand(-1, num_slots, -1)
        attended_slots = self.layer_norm(attended_slots)
        
        # Average attention weights across heads
        final_attention_weights = attention_weights.mean(dim=1).squeeze(1)  # [B, num_slots]
        
        return attended_slots, final_attention_weights


class CanonicalOrderingDiscovery(nn.Module):
    """
    Discovers canonical ordering for set-structured data
    """
    
    def __init__(self, slot_dim: int, hidden_dim: int = 128):
        super().__init__()
        
        self.slot_dim = slot_dim
        
        # Ordering network
        self.ordering_net = nn.Sequential(
            nn.Linear(slot_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)  # Single ordering score
        )
        
        # Position embeddings
        self.max_positions = 20  # Maximum number of slots
        self.position_embeddings = nn.Parameter(
            torch.randn(self.max_positions, slot_dim) * 0.02
        )
        
    def forward(self, slots: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute canonical ordering for slots
        
        Args:
            slots: [batch_size, num_slots, slot_dim]
        Returns:
            ordered_slots: [batch_size, num_slots, slot_dim]
            ordering_indices: [batch_size, num_slots]
        """
        batch_size, num_slots, _ = slots.shape
        
        # Compute ordering scores
        ordering_scores = self.ordering_net(slots).squeeze(-1)  # [B, num_slots]
        
        # Get sorting indices
        ordering_indices = torch.argsort(ordering_scores, dim=-1, descending=True)
        
        # Apply ordering
        batch_indices = torch.arange(batch_size).unsqueeze(1).expand(-1, num_slots)
        ordered_slots = slots[batch_indices, ordering_indices]
        
        # Add position embeddings
        pos_embeds = self.position_embeddings[:num_slots].unsqueeze(0)
        ordered_slots = ordered_slots + pos_embeds
        
        return ordered_slots, ordering_indices


class ActionAttentionMechanism(nn.Module):
    """
    Complete action attention mechanism combining permutation equivariance,
    action-slot attention, and canonical ordering discovery
    """
    
    def __init__(self,
                 slot_dim: int = 64,
                 action_dim: int = 4,
                 attention_dim: int = 128,
                 num_heads: int = 4,
                 use_canonical_ordering: bool = True,
                 use_permutation_equivariance: bool = True):
        super().__init__()
        
        self.slot_dim = slot_dim
        self.action_dim = action_dim
        self.use_canonical_ordering = use_canonical_ordering
        self.use_permutation_equivariance = use_permutation_equivariance
        
        # Permutation equivariant processing
        if use_permutation_equivariance:
            self.perm_eq_layer = PermutationEquivariantLayer(
                input_dim=slot_dim,
                output_dim=slot_dim,
                hidden_dim=attention_dim
            )
        
        # Action-slot attention
        self.action_slot_attention = ActionSlotAttention(
            slot_dim=slot_dim,
            action_dim=action_dim,
            attention_dim=attention_dim,
            num_heads=num_heads
        )
        
        # Canonical ordering discovery
        if use_canonical_ordering:
            self.canonical_ordering = CanonicalOrderingDiscovery(
                slot_dim=attention_dim
            )
        
        # Final processing layer
        self.final_layer = nn.Sequential(
            nn.Linear(attention_dim, attention_dim),
            nn.ReLU(),
            nn.Linear(attention_dim, slot_dim)
        )
        
    def forward(self, 
                slots: torch.Tensor, 
                action: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Complete action attention processing
        
        Args:
            slots: [batch_size, num_slots, slot_dim]
            action: [batch_size, action_dim]
        Returns:
            Dictionary with processed slots and attention information
        """
        batch_size, num_slots, _ = slots.shape
        
        processed_slots = slots
        
        # Apply permutation equivariant processing
        if self.use_permutation_equivariance:
            processed_slots = self.perm_eq_layer(processed_slots)
        
        # Apply action-slot attention
        attended_slots, attention_weights = self.action_slot_attention(
            processed_slots, action
        )
        
        # Apply canonical ordering
        ordering_indices = None
        if self.use_canonical_ordering:
            attended_slots, ordering_indices = self.canonical_ordering(attended_slots)
        
        # Final processing
        final_slots = self.final_layer(attended_slots)
        
        return {
            'processed_slots': final_slots,
            'attention_weights': attention_weights,
            'ordering_indices': ordering_indices,
            'attended_features': attended_slots
        }
    
    def get_action_relevance(self, 
                           slots: torch.Tensor, 
                           action: torch.Tensor) -> torch.Tensor:
        """
        Get relevance scores for each slot given an action
        
        Args:
            slots: [batch_size, num_slots, slot_dim]
            action: [batch_size, action_dim]
        Returns:
            relevance_scores: [batch_size, num_slots]
        """
        with torch.no_grad():
            outputs = self.forward(slots, action)
            return outputs['attention_weights']
    
    def apply_action_mask(self, 
                         slots: torch.Tensor, 
                         action: torch.Tensor,
                         mask_threshold: float = 0.1) -> torch.Tensor:
        """
        Apply action-based masking to slots
        
        Args:
            slots: [batch_size, num_slots, slot_dim]
            action: [batch_size, action_dim]
            mask_threshold: Minimum attention weight to keep slot active
        Returns:
            masked_slots: [batch_size, num_slots, slot_dim]
        """
        outputs = self.forward(slots, action)
        attention_weights = outputs['attention_weights']  # [B, num_slots]
        
        # Create mask
        mask = (attention_weights > mask_threshold).unsqueeze(-1)  # [B, num_slots, 1]
        
        # Apply mask
        masked_slots = outputs['processed_slots'] * mask.float()
        
        return masked_slots


class SetTransformer(nn.Module):
    """
    Set Transformer for processing variable-size sets with attention
    """
    
    def __init__(self,
                 input_dim: int,
                 hidden_dim: int = 128,
                 num_heads: int = 4,
                 num_layers: int = 3):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        # Input projection
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        
        # Self-attention layers
        self.attention_layers = nn.ModuleList([
            nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
            for _ in range(num_layers)
        ])
        
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(num_layers)
        ])
        
        self.feed_forwards = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim * 2),
                nn.ReLU(),
                nn.Linear(hidden_dim * 2, hidden_dim)
            ) for _ in range(num_layers)
        ])
        
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: [batch_size, seq_len, input_dim]
            mask: [batch_size, seq_len] boolean mask
        Returns:
            output: [batch_size, seq_len, hidden_dim]
        """
        # Project input
        x = self.input_projection(x)
        
        # Apply transformer layers
        for attention, norm1, ff in zip(self.attention_layers, self.layer_norms, self.feed_forwards):
            # Self-attention with residual
            attn_out, _ = attention(x, x, x, key_padding_mask=mask)
            x = norm1(x + attn_out)
            
            # Feed-forward with residual
            ff_out = ff(x)
            x = norm1(x + ff_out)
        
        return x