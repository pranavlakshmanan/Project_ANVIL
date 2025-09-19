"""
Modular Transition Model for COSMOS
Implements Neural Production Systems with neurosymbolic attention
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional, Any


class NeuralRule(nn.Module):
    """Individual neural rule in the production system"""
    
    def __init__(self,
                 slot_dim: int,
                 rule_embedding_dim: int = 128,
                 hidden_dim: int = 256):
        super().__init__()
        
        self.slot_dim = slot_dim
        self.rule_embedding_dim = rule_embedding_dim
        
        # Rule embedding (learnable)
        self.rule_embedding = nn.Parameter(torch.randn(rule_embedding_dim) * 0.02)
        
        # Condition network (checks if rule applies)
        self.condition_net = nn.Sequential(
            nn.Linear(slot_dim + rule_embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )
        
        # Effect network (computes state change)
        self.effect_net = nn.Sequential(
            nn.Linear(slot_dim + rule_embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, slot_dim)
        )
        
        # Gate network (controls rule strength)
        self.gate_net = nn.Sequential(
            nn.Linear(slot_dim + rule_embedding_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )
        
    def forward(self, slots: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Apply rule to slots
        
        Args:
            slots: [batch_size, num_slots, slot_dim]
        Returns:
            applicability: [batch_size, num_slots, 1] - rule applicability scores
            effects: [batch_size, num_slots, slot_dim] - predicted effects
            gates: [batch_size, num_slots, 1] - gate values
        """
        batch_size, num_slots, _ = slots.shape
        
        # Broadcast rule embedding to all slots
        rule_emb = self.rule_embedding.unsqueeze(0).unsqueeze(0)  # [1, 1, rule_embedding_dim]
        rule_emb = rule_emb.expand(batch_size, num_slots, -1)
        
        # Concatenate slots with rule embedding
        slot_rule_input = torch.cat([slots, rule_emb], dim=-1)
        
        # Compute rule components
        applicability = self.condition_net(slot_rule_input)  # [B, num_slots, 1]
        effects = self.effect_net(slot_rule_input)           # [B, num_slots, slot_dim]
        gates = self.gate_net(slot_rule_input)               # [B, num_slots, 1]
        
        return applicability, effects, gates


class NeurosymbolicAttention(nn.Module):
    """
    Neurosymbolic attention mechanism with symbolic keys and neural queries
    """
    
    def __init__(self,
                 slot_dim: int,
                 num_symbolic_attributes: int = 4,
                 num_attribute_values: int = 12,
                 attention_dim: int = 128):
        super().__init__()
        
        self.slot_dim = slot_dim
        self.num_symbolic_attributes = num_symbolic_attributes
        self.num_attribute_values = num_attribute_values
        self.attention_dim = attention_dim
        
        # Symbolic key embeddings
        self.symbolic_key_embeddings = nn.Parameter(
            torch.randn(num_symbolic_attributes, num_attribute_values, attention_dim) * 0.02
        )
        
        # Neural query projection
        self.query_projection = nn.Linear(slot_dim, attention_dim)
        
        # Value projection
        self.value_projection = nn.Linear(slot_dim, attention_dim)
        
        # Output projection
        self.output_projection = nn.Linear(attention_dim, slot_dim)
        
    def forward(self, 
                slots: torch.Tensor,
                symbolic_attributes: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply neurosymbolic attention
        
        Args:
            slots: [batch_size, num_slots, slot_dim]
            symbolic_attributes: [batch_size, num_slots, num_attributes, num_values]
        Returns:
            attended_slots: [batch_size, num_slots, slot_dim]
            attention_weights: [batch_size, num_slots, num_attributes * num_values]
        """
        batch_size, num_slots, _ = slots.shape
        
        # Compute neural queries
        queries = self.query_projection(slots)  # [B, num_slots, attention_dim]
        
        # Compute symbolic keys
        # symbolic_attributes: [B, num_slots, num_attributes, num_values]
        symbolic_weights = symbolic_attributes.view(
            batch_size, num_slots, -1, 1
        )  # [B, num_slots, num_attributes * num_values, 1]
        
        # Weight symbolic key embeddings
        keys_flat = self.symbolic_key_embeddings.view(-1, self.attention_dim)  # [num_attr * num_val, attention_dim]
        keys = keys_flat.unsqueeze(0).unsqueeze(0)  # [1, 1, num_attr * num_val, attention_dim]
        keys = keys.expand(batch_size, num_slots, -1, -1)
        
        # Weighted combination of symbolic keys
        weighted_keys = (keys * symbolic_weights).sum(dim=2)  # [B, num_slots, attention_dim]
        
        # Compute attention
        attention_scores = torch.sum(queries * weighted_keys, dim=-1, keepdim=True)  # [B, num_slots, 1]
        attention_weights_normalized = F.softmax(attention_scores, dim=1)
        
        # Compute values and apply attention
        values = self.value_projection(slots)  # [B, num_slots, attention_dim]
        attended_values = (values * attention_weights_normalized).sum(dim=1, keepdim=True)  # [B, 1, attention_dim]
        attended_values = attended_values.expand(-1, num_slots, -1)  # [B, num_slots, attention_dim]
        
        # Project back to slot dimension
        attended_slots = self.output_projection(attended_values)
        
        # Return attention weights
        attention_weights = symbolic_weights.squeeze(-1)  # [B, num_slots, num_attr * num_val]
        
        return attended_slots, attention_weights


class ModuleSelector(nn.Module):
    """
    Efficient module selector with O(kl + k) runtime optimization
    """
    
    def __init__(self,
                 slot_dim: int,
                 num_rules: int,
                 action_dim: int = 4,
                 selection_dim: int = 64):
        super().__init__()
        
        self.slot_dim = slot_dim
        self.num_rules = num_rules
        self.action_dim = action_dim
        self.selection_dim = selection_dim
        
        # Action embedding
        self.action_embedding = nn.Linear(action_dim, selection_dim)
        
        # Slot aggregation
        self.slot_aggregator = nn.Sequential(
            nn.Linear(slot_dim, selection_dim),
            nn.ReLU(),
            nn.Linear(selection_dim, selection_dim)
        )
        
        # Rule selection network
        self.rule_selector = nn.Sequential(
            nn.Linear(selection_dim * 2, selection_dim),
            nn.ReLU(),
            nn.Linear(selection_dim, num_rules),
            nn.Softmax(dim=-1)
        )
        
        # Slot-specific modulation
        self.slot_modulator = nn.Sequential(
            nn.Linear(slot_dim + selection_dim, selection_dim),
            nn.ReLU(),
            nn.Linear(selection_dim, num_rules)
        )
        
    def forward(self, 
                slots: torch.Tensor, 
                action: torch.Tensor) -> torch.Tensor:
        """
        Select modules/rules for each slot
        
        Args:
            slots: [batch_size, num_slots, slot_dim]
            action: [batch_size, action_dim]
        Returns:
            rule_weights: [batch_size, num_slots, num_rules]
        """
        batch_size, num_slots, _ = slots.shape
        
        # Embed action
        action_emb = self.action_embedding(action)  # [B, selection_dim]
        
        # Aggregate slots (global context)
        slot_features = self.slot_aggregator(slots)  # [B, num_slots, selection_dim]
        global_slot_context = slot_features.mean(dim=1)  # [B, selection_dim]
        
        # Global rule selection
        global_context = torch.cat([action_emb, global_slot_context], dim=-1)  # [B, selection_dim * 2]
        global_rule_weights = self.rule_selector(global_context)  # [B, num_rules]
        
        # Slot-specific modulation
        action_expanded = action_emb.unsqueeze(1).expand(-1, num_slots, -1)  # [B, num_slots, selection_dim]
        slot_action_input = torch.cat([slots, action_expanded], dim=-1)  # [B, num_slots, slot_dim + selection_dim]
        slot_modulation = self.slot_modulator(slot_action_input)  # [B, num_slots, num_rules]
        
        # Combine global and local weights
        global_weights_expanded = global_rule_weights.unsqueeze(1).expand(-1, num_slots, -1)
        final_weights = F.softmax(global_weights_expanded + slot_modulation, dim=-1)
        
        return final_weights


class NeuralProductionSystem(nn.Module):
    """
    Neural Production System with rule bank and neurosymbolic attention
    """
    
    def __init__(self,
                 slot_dim: int = 64,
                 num_rules: int = 50,
                 action_dim: int = 4,
                 rule_embedding_dim: int = 128,
                 num_symbolic_attributes: int = 4,
                 num_attribute_values: int = 12):
        super().__init__()
        
        self.slot_dim = slot_dim
        self.num_rules = num_rules
        self.action_dim = action_dim
        
        # Rule bank
        self.rules = nn.ModuleList([
            NeuralRule(slot_dim, rule_embedding_dim)
            for _ in range(num_rules)
        ])
        
        # Module selector
        self.module_selector = ModuleSelector(slot_dim, num_rules, action_dim)
        
        # Neurosymbolic attention
        self.neurosymbolic_attention = NeurosymbolicAttention(
            slot_dim, num_symbolic_attributes, num_attribute_values
        )
        
        # Residual connection
        self.residual_gate = nn.Sequential(
            nn.Linear(slot_dim, slot_dim),
            nn.Sigmoid()
        )
        
    def forward(self, 
                slots: torch.Tensor,
                action: torch.Tensor,
                symbolic_attributes: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Apply neural production system
        
        Args:
            slots: [batch_size, num_slots, slot_dim]
            action: [batch_size, action_dim] 
            symbolic_attributes: [batch_size, num_slots, num_attributes, num_values]
        Returns:
            Dictionary with next slots and intermediate outputs
        """
        batch_size, num_slots, _ = slots.shape
        
        # Select rules for each slot
        rule_weights = self.module_selector(slots, action)  # [B, num_slots, num_rules]
        
        # Apply neurosymbolic attention if symbolic attributes provided
        attended_slots = slots
        attention_weights = None
        if symbolic_attributes is not None:
            attended_slots, attention_weights = self.neurosymbolic_attention(
                slots, symbolic_attributes
            )
        
        # Apply rules
        all_applicabilities = []
        all_effects = []
        all_gates = []
        
        for i, rule in enumerate(self.rules):
            applicability, effects, gates = rule(attended_slots)
            all_applicabilities.append(applicability)
            all_effects.append(effects)
            all_gates.append(gates)
        
        # Stack rule outputs
        applicabilities = torch.stack(all_applicabilities, dim=-1)  # [B, num_slots, 1, num_rules]
        effects = torch.stack(all_effects, dim=-1)                  # [B, num_slots, slot_dim, num_rules]
        gates = torch.stack(all_gates, dim=-1)                      # [B, num_slots, 1, num_rules]
        
        # Weight by rule selection
        rule_weights_expanded = rule_weights.unsqueeze(2)  # [B, num_slots, 1, num_rules]
        
        # Compute weighted effects
        weighted_applicabilities = (applicabilities * rule_weights_expanded).sum(dim=-1)  # [B, num_slots, 1]
        weighted_effects = (effects * rule_weights_expanded.unsqueeze(2)).sum(dim=-1)     # [B, num_slots, slot_dim]
        weighted_gates = (gates * rule_weights_expanded).sum(dim=-1)                      # [B, num_slots, 1]
        
        # Apply effects with gating
        delta_slots = weighted_effects * weighted_gates * weighted_applicabilities
        
        # Residual connection
        residual_weights = self.residual_gate(slots)
        next_slots = slots * residual_weights + delta_slots
        
        return {
            'next_slots': next_slots,
            'rule_weights': rule_weights,
            'applicabilities': weighted_applicabilities,
            'effects': weighted_effects,
            'gates': weighted_gates,
            'attention_weights': attention_weights,
            'delta_slots': delta_slots
        }


class ModularTransitionModel(nn.Module):
    """
    Complete modular transition model combining all COSMOS components
    """
    
    def __init__(self,
                 slot_autoencoder: nn.Module,
                 neurosymbolic_encoder: nn.Module,
                 action_attention: nn.Module,
                 production_system_config: Optional[Dict] = None):
        super().__init__()
        
        self.slot_autoencoder = slot_autoencoder
        self.neurosymbolic_encoder = neurosymbolic_encoder
        self.action_attention = action_attention
        
        # Neural production system
        nps_config = production_system_config or {}
        self.production_system = NeuralProductionSystem(
            slot_dim=slot_autoencoder.slot_dim,
            **nps_config
        )
        
        # Prediction head for next frame reconstruction
        self.next_frame_predictor = nn.Sequential(
            nn.Linear(slot_autoencoder.slot_dim, slot_autoencoder.slot_dim * 2),
            nn.ReLU(),
            nn.Linear(slot_autoencoder.slot_dim * 2, slot_autoencoder.slot_dim)
        )
        
    def forward(self, 
                current_image: torch.Tensor,
                action: torch.Tensor,
                next_image: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Complete forward pass of modular transition model
        
        Args:
            current_image: [batch_size, channels, height, width]
            action: [batch_size, action_dim]
            next_image: [batch_size, channels, height, width] (optional, for training)
        Returns:
            Dictionary with predictions and intermediate representations
        """
        # Encode current scene
        scene_representation = self.neurosymbolic_encoder.get_scene_representation(current_image)
        current_slots = scene_representation['neural_slots']
        symbolic_attributes = self._convert_symbolic_attributes(
            scene_representation['symbolic_attributes']
        )
        
        # Apply action attention
        action_attended = self.action_attention(current_slots, action)
        attended_slots = action_attended['processed_slots']
        
        # Apply neural production system
        transition_outputs = self.production_system(
            attended_slots, action, symbolic_attributes
        )
        predicted_next_slots = transition_outputs['next_slots']
        
        # Predict next frame
        predicted_next_slots_refined = self.next_frame_predictor(predicted_next_slots)
        
        # Decode predicted slots to image
        decoder_outputs = self.slot_autoencoder.decoder(predicted_next_slots_refined)
        predicted_next_image, predicted_masks = decoder_outputs
        
        outputs = {
            # Input representations
            'current_slots': current_slots,
            'symbolic_attributes': symbolic_attributes,
            'scene_representation': scene_representation,
            
            # Action processing
            'action_attention_weights': action_attended['attention_weights'],
            'attended_slots': attended_slots,
            
            # Transition dynamics
            'predicted_next_slots': predicted_next_slots,
            'predicted_next_slots_refined': predicted_next_slots_refined,
            'rule_weights': transition_outputs['rule_weights'],
            'rule_applicabilities': transition_outputs['applicabilities'],
            
            # Predictions
            'predicted_next_image': predicted_next_image,
            'predicted_masks': predicted_masks
        }
        
        # Add loss computation if next image provided
        if next_image is not None:
            outputs.update(self._compute_losses(outputs, next_image))
        
        return outputs
    
    def _convert_symbolic_attributes(self, symbolic_attributes: List[List[Dict]]) -> torch.Tensor:
        """
        Convert symbolic attributes to tensor format
        
        Args:
            symbolic_attributes: List of batch items, each containing list of slot attributes
        Returns:
            tensor: [batch_size, num_slots, num_attributes, num_values]
        """
        batch_size = len(symbolic_attributes)
        num_slots = len(symbolic_attributes[0])
        num_attributes = 4  # color, shape, size, material
        num_values = 12     # max values per attribute
        
        tensor = torch.zeros(batch_size, num_slots, num_attributes, num_values)
        
        attribute_names = ['color', 'shape', 'size', 'material']
        
        for b in range(batch_size):
            for s in range(num_slots):
                slot_attrs = symbolic_attributes[b][s]
                
                for a, attr_name in enumerate(attribute_names):
                    if attr_name in slot_attrs:
                        # This is a simplified mapping - in practice you'd have proper vocab indexing
                        value_idx = hash(slot_attrs[attr_name]) % num_values
                        tensor[b, s, a, value_idx] = 1.0
        
        return tensor
    
    def _compute_losses(self, outputs: Dict, target_image: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Compute training losses"""
        predicted_image = outputs['predicted_next_image']
        
        # Reconstruction loss
        reconstruction_loss = F.mse_loss(predicted_image, target_image)
        
        # Additional losses can be added here
        losses = {
            'reconstruction_loss': reconstruction_loss,
            'total_loss': reconstruction_loss
        }
        
        return losses
    
    def predict_next_frame(self, image: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Predict next frame given current image and action"""
        with torch.no_grad():
            outputs = self.forward(image, action)
            return outputs['predicted_next_image']
    
    def get_slot_dynamics(self, 
                         image: torch.Tensor, 
                         action: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Get detailed slot-level dynamics"""
        with torch.no_grad():
            outputs = self.forward(image, action)
            
            return {
                'current_slots': outputs['current_slots'],
                'predicted_next_slots': outputs['predicted_next_slots'],
                'rule_weights': outputs['rule_weights'],
                'rule_applicabilities': outputs['rule_applicabilities'],
                'action_attention_weights': outputs['action_attention_weights']
            }