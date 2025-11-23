#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Model architecture for FiNaReason-KD training
BERT-based model with custom head for reasoning
"""

import torch
import torch.nn as nn
from transformers import BertModel, BertPreTrainedModel, RobertaModel
from config import parameters as conf


class Bert_model(nn.Module):
    """
    BERT-based model for financial reasoning with CoT
    """
    def __init__(self, hidden_size=768, dropout_rate=0.1):
        super(Bert_model, self).__init__()
        
        self.hidden_size = hidden_size
        self.dropout_rate = dropout_rate
        
        # Load pretrained BERT/RoBERTa
        if conf.pretrained_model == "bert":
            self.encoder = BertModel.from_pretrained(conf.model_size)
        elif conf.pretrained_model == "roberta":
            self.encoder = RobertaModel.from_pretrained(conf.model_size)
        else:
            raise ValueError(f"Unknown pretrained model: {conf.pretrained_model}")
        
        # Get vocab size from encoder
        self.vocab_size = self.encoder.config.vocab_size
        
        # Custom reasoning head
        self.reasoning_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 2),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size * 2, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout_rate)
        )
        
        # Output projection to vocabulary
        self.output_projection = nn.Linear(hidden_size, self.vocab_size)
        
        # Dropout
        self.dropout = nn.Dropout(dropout_rate)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights for custom layers"""
        for module in [self.reasoning_head, self.output_projection]:
            if isinstance(module, nn.Linear):
                module.weight.data.normal_(mean=0.0, std=0.02)
                if module.bias is not None:
                    module.bias.data.zero_()
            elif isinstance(module, nn.Sequential):
                for sub_module in module:
                    if isinstance(sub_module, nn.Linear):
                        sub_module.weight.data.normal_(mean=0.0, std=0.02)
                        if sub_module.bias is not None:
                            sub_module.bias.data.zero_()
    
    def forward(self, is_training, input_ids, attention_mask, token_type_ids, 
                device=None, output_hidden_states=False):
        """
        Forward pass
        
        Args:
            is_training: Boolean, whether in training mode
            input_ids: [batch_size, seq_len]
            attention_mask: [batch_size, seq_len]
            token_type_ids: [batch_size, seq_len]
            device: torch device
            output_hidden_states: Whether to return hidden states
        
        Returns:
            logits: [batch_size, seq_len, vocab_size]
            or tuple of (logits, hidden_states) if output_hidden_states=True
        """
        # Encode input with BERT/RoBERTa
        encoder_outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids if conf.pretrained_model == "bert" else None,
            output_hidden_states=output_hidden_states,
            return_dict=True
        )
        
        # Get sequence output [batch_size, seq_len, hidden_size]
        sequence_output = encoder_outputs.last_hidden_state
        
        # Apply dropout
        sequence_output = self.dropout(sequence_output)
        
        # Apply reasoning head
        reasoning_output = self.reasoning_head(sequence_output)
        
        # Project to vocabulary
        logits = self.output_projection(reasoning_output)
        
        if output_hidden_states:
            return logits, encoder_outputs.hidden_states
        
        return logits
    
    def get_encoder_parameters(self):
        """Get encoder (BERT/RoBERTa) parameters"""
        return self.encoder.parameters()
    
    def get_head_parameters(self):
        """Get custom head parameters"""
        params = list(self.reasoning_head.parameters()) + \
                 list(self.output_projection.parameters())
        return params
    
    def freeze_encoder(self):
        """Freeze encoder weights (useful for LoRA)"""
        for param in self.encoder.parameters():
            param.requires_grad = False
        print("✓ Encoder weights frozen")
    
    def unfreeze_encoder(self):
        """Unfreeze encoder weights"""
        for param in self.encoder.parameters():
            param.requires_grad = True
        print("✓ Encoder weights unfrozen")


class Bert_model_with_program_decoder(nn.Module):
    """
    Extended model with separate program decoder
    For generating structured programs/equations
    """
    def __init__(self, hidden_size=768, dropout_rate=0.1, 
                 num_operations=20, num_constants=10):
        super(Bert_model_with_program_decoder, self).__init__()
        
        self.hidden_size = hidden_size
        self.dropout_rate = dropout_rate
        
        # Base BERT model
        self.base_model = Bert_model(hidden_size, dropout_rate)
        
        # Program decoder for structured output
        self.program_decoder = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size, num_operations + num_constants)
        )
        
        self.num_operations = num_operations
        self.num_constants = num_constants
    
    def forward(self, is_training, input_ids, attention_mask, token_type_ids,
                device=None, return_program_logits=False):
        """
        Forward pass with optional program logits
        
        Args:
            is_training: Boolean
            input_ids, attention_mask, token_type_ids: Input tensors
            device: torch device
            return_program_logits: Whether to return program decoder output
        
        Returns:
            logits: Text generation logits
            program_logits (optional): Program generation logits
        """
        # Get base model output with hidden states
        logits, hidden_states = self.base_model(
            is_training, input_ids, attention_mask, token_type_ids,
            device, output_hidden_states=True
        )
        
        if return_program_logits:
            # Use [CLS] token representation for program
            cls_output = hidden_states[-1][:, 0, :]  # [batch_size, hidden_size]
            program_logits = self.program_decoder(cls_output)
            return logits, program_logits
        
        return logits


# ============================================================
# MODEL FACTORY
# ============================================================
def create_model(model_type="base", hidden_size=768, dropout_rate=0.1, **kwargs):
    """
    Factory function to create models
    
    Args:
        model_type: "base" or "program_decoder"
        hidden_size: Hidden size (768 for base, 1024 for large)
        dropout_rate: Dropout rate
        **kwargs: Additional arguments for specific model types
    
    Returns:
        model: PyTorch model
    """
    if model_type == "base":
        return Bert_model(hidden_size, dropout_rate)
    elif model_type == "program_decoder":
        return Bert_model_with_program_decoder(
            hidden_size, dropout_rate,
            num_operations=kwargs.get('num_operations', 20),
            num_constants=kwargs.get('num_constants', 10)
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")


# ============================================================
# MODEL UTILITIES
# ============================================================
def count_parameters(model):
    """Count total and trainable parameters"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        'total': total,
        'trainable': trainable,
        'frozen': total - trainable,
        'trainable_percent': 100 * trainable / total if total > 0 else 0
    }


def print_model_info(model, name="Model"):
    """Print model information"""
    params = count_parameters(model)
    
    print(f"\n{'='*60}")
    print(f"{name} Information")
    print(f"{'='*60}")
    print(f"Total parameters:      {params['total']:,}")
    print(f"Trainable parameters:  {params['trainable']:,}")
    print(f"Frozen parameters:     {params['frozen']:,}")
    print(f"Trainable percentage:  {params['trainable_percent']:.2f}%")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    # Test model creation
    print("Testing model creation...")
    
    model = create_model("base", hidden_size=768, dropout_rate=0.1)
    print_model_info(model, "Base BERT Model")
    
    # Test forward pass
    batch_size = 2
    seq_len = 128
    
    input_ids = torch.randint(0, 30000, (batch_size, seq_len))
    attention_mask = torch.ones(batch_size, seq_len)
    token_type_ids = torch.zeros(batch_size, seq_len, dtype=torch.long)
    
    print("Testing forward pass...")
    logits = model(True, input_ids, attention_mask, token_type_ids)
    print(f"✓ Output shape: {logits.shape}")
    print(f"  Expected: [{batch_size}, {seq_len}, vocab_size]")
    
    print("\n✓ Model test successful!")