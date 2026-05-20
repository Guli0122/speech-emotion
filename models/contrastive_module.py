"""
Cross-Modal Contrastive Learning Module.

Implements InfoNCE-based contrastive loss for audio-text semantic alignment.
Based on user's specification:
- Positive pairs: audio-text from the same utterance
- Negative pairs: audio-text from different utterances in the batch
- Similarity: cosine similarity
- Loss: symmetric InfoNCE (audio-to-text and text-to-audio)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ProjectionHead(nn.Module):
    """
    Projects features to contrastive learning latent space and applies L2 normalization.
    F_hat = Norm(W * F + b)
    """
    def __init__(self, input_dim=128, hidden_dim=128, output_dim=128, dropout=0.1):
        super(ProjectionHead, self).__init__()

        self.projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim)
        )

    def forward(self, x):
        """
        Args:
            x: [batch, input_dim] input features
        Returns:
            [batch, output_dim] L2-normalized projected features
        """
        projected = self.projection(x)
        return F.normalize(projected, p=2, dim=1)


class CrossModalContrastiveLoss(nn.Module):
    """
    InfoNCE-based cross-modal contrastive loss for audio-text alignment.

    Implements the symmetric loss from user's specification:
    L_a = -1/N Σ log(exp(sim(F_hat_a^i, F_hat_t^i)/τ) / Σ_j exp(sim(F_hat_a^i, F_hat_t^j)/τ))
    L_t = -1/N Σ log(exp(sim(F_hat_t^i, F_hat_a^i)/τ) / Σ_j exp(sim(F_hat_t^i, F_hat_a^j)/τ))
    L_cont = 1/2 (L_a + L_t)

    where sim(u,v) = (u·v) / (||u||·||v||)
    """
    def __init__(self, temperature=0.07):
        super(CrossModalContrastiveLoss, self).__init__()
        self.tau = temperature

    def forward(self, audio_features, text_features):
        """
        Compute symmetric InfoNCE loss.

        Args:
            audio_features: [batch, dim] L2-normalized audio features after projection head
            text_features: [batch, dim] L2-normalized text features after projection head
        Returns:
            loss: scalar contrastive loss
        """
        batch_size = audio_features.shape[0]

        # Compute similarity matrix: [batch, batch]
        # sim(u,v) = (u·v) / (||u||·||v||) - but inputs are already L2 normalized
        similarity_matrix = torch.matmul(audio_features, text_features.T) / self.tau

        # Labels are the diagonal - each sample's audio matches its own text
        # For InfoNCE, we use the diagonal as positive samples

        # Compute log softmax over rows (audio-to-text)
        log_probs = F.log_softmax(similarity_matrix, dim=1)

        # Positive loss: only the diagonal elements (i,i)
        # L_a = -1/N Σ log(exp(sim_ii/τ) / Σ_j exp(sim_ij/τ))
        # This equals -1/N * Σ log_softmax[i,i]
        positive_loss = -log_probs.diag().mean()

        # Compute log softmax over columns (text-to-audio)
        log_probs_t = F.log_softmax(similarity_matrix.T, dim=1)

        # L_t = -1/N Σ log(exp(sim_ii/τ) / Σ_j exp(sim_ji/τ))
        positive_loss_t = -log_probs_t.diag().mean()

        # Symmetric loss
        loss = 0.5 * (positive_loss + positive_loss_t)

        return loss


class MultiModalContrastiveLoss(nn.Module):
    """
    Multi-modal contrastive loss combining multiple audio branches with text.

    Computes contrastive loss between each audio branch (spec, mfcc, wav) and text,
    then sums them for a combined loss.
    """
    def __init__(self, temperature=0.07):
        super(MultiModalContrastiveLoss, self).__init__()
        self.contrastive_loss = CrossModalContrastiveLoss(temperature)

    def forward(self, audio_spec_proj, audio_mfcc_proj, audio_wav_proj, text_proj):
        """
        Args:
            audio_spec_proj: [batch, dim] projected spectrogram features
            audio_mfcc_proj: [batch, dim] projected MFCC features
            audio_wav_proj: [batch, dim] projected Wav2Vec features
            text_proj: [batch, dim] projected text features
        Returns:
            total_loss: combined contrastive loss
        """
        loss_spec = self.contrastive_loss(audio_spec_proj, text_proj)
        loss_mfcc = self.contrastive_loss(audio_mfcc_proj, text_proj)
        loss_wav = self.contrastive_loss(audio_wav_proj, text_proj)

        total_loss = loss_spec + loss_mfcc + loss_wav

        return total_loss
