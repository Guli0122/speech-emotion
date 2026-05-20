"""
Text Encoder using pre-trained BERT model.
Projects BERT [CLS] embeddings to a lower-dimensional space for fusion.
"""
import torch
import torch.nn as nn


class TextEncoder(nn.Module):
    """
    Text encoder that projects BERT features to a lower-dimensional space.

    Input:  [batch, 768] BERT [CLS] embeddings (pre-extracted)
    Output: [batch, output_dim] projected features
    """
    def __init__(self, input_dim=768, hidden_dim=256, output_dim=128, dropout=0.1):
        super(TextEncoder, self).__init__()

        self.projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, text_features):
        """
        Args:
            text_features: [batch, 768] pre-extracted BERT [CLS] features
        Returns:
            text_embedding: [batch, output_dim] projected text features
        """
        return self.projection(text_features)
