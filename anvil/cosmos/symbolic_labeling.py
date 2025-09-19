"""
Symbolic Labeling Module for COSMOS
Implements neurosymbolic scene encoding with CLIP integration
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import clip


class CLIPEncoder:
    """CLIP-based vision-language encoder for symbolic grounding"""
    
    def __init__(self, model_name: str = "ViT-B/32", device: str = "cuda"):
        self.device = device
        self.model, self.preprocess = clip.load(model_name, device=device)
        self.model.eval()
        
        # Common object attributes for grounding
        self.color_attributes = [
            "red", "blue", "green", "yellow", "orange", "purple", 
            "pink", "brown", "black", "white", "gray", "grey"
        ]
        
        self.shape_attributes = [
            "square", "circle", "triangle", "rectangle", "oval", 
            "diamond", "star", "heart", "cross", "line"
        ]
        
        self.size_attributes = [
            "small", "medium", "large", "tiny", "huge", "big", "little"
        ]
        
        self.material_attributes = [
            "metal", "wood", "plastic", "glass", "fabric", "stone", "paper"
        ]
        
        # Build attribute vocabulary
        self.all_attributes = (self.color_attributes + self.shape_attributes + 
                             self.size_attributes + self.material_attributes)
        
        # Precompute text embeddings for efficiency
        self._precompute_text_embeddings()
    
    def _precompute_text_embeddings(self):
        """Precompute text embeddings for all attributes"""
        text_queries = [f"a {attr} object" for attr in self.all_attributes]
        text_tokens = clip.tokenize(text_queries).to(self.device)
        
        with torch.no_grad():
            self.text_embeddings = self.model.encode_text(text_tokens)
            self.text_embeddings = F.normalize(self.text_embeddings, dim=-1)
    
    def extract_attributes(self, image_patches: torch.Tensor, top_k: int = 3) -> List[Dict[str, Any]]:
        """
        Extract symbolic attributes from image patches using CLIP
        
        Args:
            image_patches: [batch_size, num_patches, channels, height, width]
            top_k: Number of top attributes to return per patch
            
        Returns:
            List of attribute dictionaries for each patch
        """
        batch_size, num_patches = image_patches.shape[:2]
        
        # Flatten patches for processing
        patches_flat = image_patches.view(-1, *image_patches.shape[2:])
        
        # Encode image patches
        with torch.no_grad():
            image_embeddings = self.model.encode_image(patches_flat)
            image_embeddings = F.normalize(image_embeddings, dim=-1)
        
        # Compute similarities
        similarities = torch.matmul(image_embeddings, self.text_embeddings.T)
        
        # Get top-k attributes for each patch
        top_similarities, top_indices = torch.topk(similarities, top_k, dim=-1)
        
        # Convert to attribute dictionaries
        results = []
        for i in range(len(patches_flat)):
            patch_attributes = {}
            
            for j in range(top_k):
                attr_idx = top_indices[i, j].item()
                attr_name = self.all_attributes[attr_idx]
                attr_score = top_similarities[i, j].item()
                
                # Categorize attributes
                if attr_name in self.color_attributes:
                    patch_attributes['color'] = (attr_name, attr_score)
                elif attr_name in self.shape_attributes:
                    patch_attributes['shape'] = (attr_name, attr_score)
                elif attr_name in self.size_attributes:
                    patch_attributes['size'] = (attr_name, attr_score)
                elif attr_name in self.material_attributes:
                    patch_attributes['material'] = (attr_name, attr_score)
            
            results.append(patch_attributes)
        
        # Reshape back to original batch structure
        structured_results = []
        for b in range(batch_size):
            batch_results = []
            for p in range(num_patches):
                idx = b * num_patches + p
                batch_results.append(results[idx])
            structured_results.append(batch_results)
        
        return structured_results


class GumbelSoftmax(nn.Module):
    """Gumbel-Softmax for discrete attribute selection"""
    
    def __init__(self, temperature: float = 1.0, hard: bool = False):
        super().__init__()
        self.temperature = temperature
        self.hard = hard
    
    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Apply Gumbel-Softmax to logits
        
        Args:
            logits: [batch_size, num_categories]
        Returns:
            samples: [batch_size, num_categories]
        """
        if self.training:
            return F.gumbel_softmax(logits, tau=self.temperature, hard=self.hard, dim=-1)
        else:
            # Use argmax during inference
            if self.hard:
                index = logits.argmax(dim=-1, keepdim=True)
                result = torch.zeros_like(logits)
                result.scatter_(-1, index, 1.0)
                return result
            else:
                return F.softmax(logits, dim=-1)


class SymbolicLabelingModule(nn.Module):
    """
    Symbolic Labeling Module that converts neural representations to symbolic attributes
    """
    
    def __init__(self,
                 slot_dim: int = 64,
                 num_color_classes: int = 12,
                 num_shape_classes: int = 10,
                 num_size_classes: int = 7,
                 num_material_classes: int = 7,
                 hidden_dim: int = 128,
                 temperature: float = 1.0):
        super().__init__()
        
        self.slot_dim = slot_dim
        self.num_color_classes = num_color_classes
        self.num_shape_classes = num_shape_classes
        self.num_size_classes = num_size_classes
        self.num_material_classes = num_material_classes
        
        # Attribute prediction heads
        self.color_head = nn.Sequential(
            nn.Linear(slot_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_color_classes)
        )
        
        self.shape_head = nn.Sequential(
            nn.Linear(slot_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_shape_classes)
        )
        
        self.size_head = nn.Sequential(
            nn.Linear(slot_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_size_classes)
        )
        
        self.material_head = nn.Sequential(
            nn.Linear(slot_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_material_classes)
        )
        
        # Gumbel-Softmax layers
        self.gumbel_color = GumbelSoftmax(temperature, hard=True)
        self.gumbel_shape = GumbelSoftmax(temperature, hard=True)
        self.gumbel_size = GumbelSoftmax(temperature, hard=True)
        self.gumbel_material = GumbelSoftmax(temperature, hard=True)
        
        # Attribute vocabularies (should match CLIP encoder)
        self.color_vocab = [
            "red", "blue", "green", "yellow", "orange", "purple",
            "pink", "brown", "black", "white", "gray", "none"
        ]
        
        self.shape_vocab = [
            "square", "circle", "triangle", "rectangle", "oval",
            "diamond", "star", "heart", "cross", "none"
        ]
        
        self.size_vocab = [
            "tiny", "small", "medium", "large", "huge", "unknown", "none"
        ]
        
        self.material_vocab = [
            "metal", "wood", "plastic", "glass", "fabric", "stone", "none"
        ]
    
    def forward(self, slots: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Convert slot representations to symbolic attributes
        
        Args:
            slots: [batch_size, num_slots, slot_dim]
        Returns:
            Dictionary of symbolic attributes
        """
        batch_size, num_slots, _ = slots.shape
        
        # Predict attribute logits
        color_logits = self.color_head(slots)  # [B, num_slots, num_color_classes]
        shape_logits = self.shape_head(slots)  # [B, num_slots, num_shape_classes]
        size_logits = self.size_head(slots)    # [B, num_slots, num_size_classes]
        material_logits = self.material_head(slots)  # [B, num_slots, num_material_classes]
        
        # Apply Gumbel-Softmax for discrete selection
        color_probs = self.gumbel_color(color_logits.view(-1, self.num_color_classes))
        shape_probs = self.gumbel_shape(shape_logits.view(-1, self.num_shape_classes))
        size_probs = self.gumbel_size(size_logits.view(-1, self.num_size_classes))
        material_probs = self.gumbel_material(material_logits.view(-1, self.num_material_classes))
        
        # Reshape back
        color_probs = color_probs.view(batch_size, num_slots, -1)
        shape_probs = shape_probs.view(batch_size, num_slots, -1)
        size_probs = size_probs.view(batch_size, num_slots, -1)
        material_probs = material_probs.view(batch_size, num_slots, -1)
        
        return {
            'color_logits': color_logits,
            'shape_logits': shape_logits,
            'size_logits': size_logits,
            'material_logits': material_logits,
            'color_probs': color_probs,
            'shape_probs': shape_probs,
            'size_probs': size_probs,
            'material_probs': material_probs
        }
    
    def get_symbolic_attributes(self, slots: torch.Tensor) -> List[List[Dict[str, str]]]:
        """
        Get human-readable symbolic attributes
        
        Args:
            slots: [batch_size, num_slots, slot_dim]
        Returns:
            List of lists of attribute dictionaries
        """
        with torch.no_grad():
            outputs = self.forward(slots)
            
            # Get argmax predictions
            color_indices = outputs['color_logits'].argmax(dim=-1)  # [B, num_slots]
            shape_indices = outputs['shape_logits'].argmax(dim=-1)
            size_indices = outputs['size_logits'].argmax(dim=-1)
            material_indices = outputs['material_logits'].argmax(dim=-1)
            
            batch_size, num_slots = color_indices.shape
            
            results = []
            for b in range(batch_size):
                batch_attributes = []
                for s in range(num_slots):
                    slot_attributes = {
                        'color': self.color_vocab[color_indices[b, s].item()],
                        'shape': self.shape_vocab[shape_indices[b, s].item()],
                        'size': self.size_vocab[size_indices[b, s].item()],
                        'material': self.material_vocab[material_indices[b, s].item()]
                    }
                    batch_attributes.append(slot_attributes)
                results.append(batch_attributes)
            
            return results


class NeurosymbolicEncoder(nn.Module):
    """
    Complete neurosymbolic encoder combining slot attention with symbolic labeling
    """
    
    def __init__(self,
                 slot_autoencoder: nn.Module,
                 use_clip: bool = True,
                 clip_model_name: str = "ViT-B/32",
                 symbolic_labeling_config: Optional[Dict] = None):
        super().__init__()
        
        self.slot_autoencoder = slot_autoencoder
        self.use_clip = use_clip
        
        # Initialize CLIP encoder if requested
        if use_clip:
            self.clip_encoder = CLIPEncoder(clip_model_name)
        
        # Initialize symbolic labeling module
        slm_config = symbolic_labeling_config or {}
        self.symbolic_labeling = SymbolicLabelingModule(
            slot_dim=slot_autoencoder.slot_dim,
            **slm_config
        )
    
    def forward(self, image: torch.Tensor) -> Dict[str, Any]:
        """
        Complete neurosymbolic encoding pipeline
        
        Args:
            image: [batch_size, channels, height, width]
        Returns:
            Dictionary with neural slots and symbolic attributes
        """
        # Get slot representations
        slot_outputs = self.slot_autoencoder(image)
        slots = slot_outputs['slots']  # [batch_size, num_slots, slot_dim]
        
        # Get symbolic attributes
        symbolic_outputs = self.symbolic_labeling(slots)
        
        # Optionally use CLIP for additional grounding
        clip_attributes = None
        if self.use_clip and hasattr(self, 'clip_encoder'):
            # Extract patches from attention masks
            attention_masks = slot_outputs['attention']  # [B, num_slots, H, W]
            patches = self._extract_patches_from_attention(image, attention_masks)
            clip_attributes = self.clip_encoder.extract_attributes(patches)
        
        return {
            # Neural representations
            'slots': slots,
            'reconstruction': slot_outputs['reconstruction'],
            'masks': slot_outputs['masks'],
            'attention': slot_outputs['attention'],
            
            # Symbolic representations
            'symbolic_logits': {
                'color': symbolic_outputs['color_logits'],
                'shape': symbolic_outputs['shape_logits'],
                'size': symbolic_outputs['size_logits'],
                'material': symbolic_outputs['material_logits']
            },
            'symbolic_probs': {
                'color': symbolic_outputs['color_probs'],
                'shape': symbolic_outputs['shape_probs'],
                'size': symbolic_outputs['size_probs'],
                'material': symbolic_outputs['material_probs']
            },
            
            # CLIP grounding (if available)
            'clip_attributes': clip_attributes
        }
    
    def _extract_patches_from_attention(self, 
                                      image: torch.Tensor, 
                                      attention: torch.Tensor,
                                      patch_size: int = 32) -> torch.Tensor:
        """
        Extract image patches based on attention masks
        
        Args:
            image: [batch_size, channels, height, width]
            attention: [batch_size, num_slots, height, width]
            patch_size: Size of extracted patches
        Returns:
            patches: [batch_size, num_slots, channels, patch_size, patch_size]
        """
        batch_size, num_slots, height, width = attention.shape
        channels = image.shape[1]
        
        patches = []
        
        for b in range(batch_size):
            batch_patches = []
            
            for s in range(num_slots):
                # Find center of attention
                attn_map = attention[b, s]
                
                # Get center of mass of attention
                y_coords, x_coords = torch.meshgrid(
                    torch.arange(height, device=image.device),
                    torch.arange(width, device=image.device),
                    indexing='ij'
                )
                
                total_attention = attn_map.sum()
                if total_attention > 0:
                    center_y = (attn_map * y_coords).sum() / total_attention
                    center_x = (attn_map * x_coords).sum() / total_attention
                else:
                    center_y = height // 2
                    center_x = width // 2
                
                # Extract patch around center
                center_y = int(center_y.item())
                center_x = int(center_x.item())
                
                half_patch = patch_size // 2
                y1 = max(0, center_y - half_patch)
                y2 = min(height, center_y + half_patch)
                x1 = max(0, center_x - half_patch)
                x2 = min(width, center_x + half_patch)
                
                patch = image[b, :, y1:y2, x1:x2]
                
                # Resize to fixed size
                patch = F.interpolate(
                    patch.unsqueeze(0), 
                    size=(patch_size, patch_size), 
                    mode='bilinear', 
                    align_corners=False
                ).squeeze(0)
                
                batch_patches.append(patch)
            
            batch_patches = torch.stack(batch_patches, dim=0)
            patches.append(batch_patches)
        
        return torch.stack(patches, dim=0)
    
    def get_scene_representation(self, image: torch.Tensor) -> Dict[str, Any]:
        """Get complete scene representation with both neural and symbolic components"""
        outputs = self.forward(image)
        
        # Get human-readable symbolic attributes
        symbolic_attributes = self.symbolic_labeling.get_symbolic_attributes(outputs['slots'])
        
        return {
            'neural_slots': outputs['slots'],
            'symbolic_attributes': symbolic_attributes,
            'clip_attributes': outputs.get('clip_attributes'),
            'reconstruction': outputs['reconstruction'],
            'attention_masks': outputs['attention']
        }