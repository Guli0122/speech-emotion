"""
TAU-CA-MSER: Text-Audio Contrastive Alignment with Uncertainty-Aware Fusion

Model architecture:
  1. Audio segment encoder (CA-MSER: AlexNet+BiLSTM+Wav2Vec2)
  2. Attention pooling -> utterance-level audio embedding
  3. Text encoder (BERT, frozen) -> text embedding
  4. Alignment projection heads -> CLIP contrastive loss
  5. Gaussian projection heads -> mu/var for uncertainty
  6. Precision-weighted fusion -> emotion classifier

MVP version: sample-level uncertainty fusion, utterance-level CLIP.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Wav2Vec2Model

from models.ser_spec import SER_AlexNet


# =============================================================================
# Audio Segment Encoder (reuses CA-MSER 3-branch architecture)
# =============================================================================

class AudioSegmentEncoder(nn.Module):
    """
    CA-MSER audio encoder producing 128-dim segment embeddings.
    Input: (spectrogram, MFCC, waveform) triple
    Output: h_seg [batch, 128]
    """
    def __init__(self, wav2vec2_path=None, freeze_wav2vec2=False):
        super().__init__()
        if wav2vec2_path is None:
            wav2vec2_path = "/data/yxf/CA-MSER-BERT/features_extraction/pretrained_model/wav2vec2-base-960h"

        # Spectrogram CNN
        self.alexnet_model = SER_AlexNet(num_classes=4, in_ch=3, pretrained=True)
        self.post_spec_dropout = nn.Dropout(p=0.1)
        self.post_spec_layer = nn.Linear(9216, 128)

        # MFCC BiLSTM
        self.lstm_mfcc = nn.LSTM(input_size=40, hidden_size=256, num_layers=2,
                                  batch_first=True, dropout=0.5, bidirectional=True)
        self.post_mfcc_dropout = nn.Dropout(p=0.1)
        self.post_mfcc_layer = nn.Linear(153600, 128)

        # Spec+MFCC -> attention for Wav2Vec
        self.post_spec_mfcc_att_dropout = nn.Dropout(p=0.1)
        self.post_spec_mfcc_att_layer = nn.Linear(256, 149)

        # Wav2Vec 2.0
        self.wav2vec2_model = Wav2Vec2Model.from_pretrained(wav2vec2_path)
        if freeze_wav2vec2:
            for param in self.wav2vec2_model.parameters():
                param.requires_grad = False
        self.post_wav_dropout = nn.Dropout(p=0.1)
        self.post_wav_layer = nn.Linear(768, 128)

        # Audio fusion: concat -> 384 -> 128 -> 128 (segment-level)
        self.post_att_dropout = nn.Dropout(p=0.1)
        self.post_att_layer_1 = nn.Linear(384, 128)
        self.post_att_layer_2 = nn.Linear(128, 128)

    def forward(self, seg_spec, seg_mfcc, seg_audio):
        """
        Args:
            seg_spec:  [batch, 3, F, T] or [batch, 3, 256, 384]
            seg_mfcc:  [batch, 300, 40]
            seg_audio: [batch, 48000]

        Returns:
            h_seg: [batch, 128] segment-level audio embedding
        """
        device = seg_spec.device

        # AlexNet expects [3, 256, 384] with ImageNet normalization
        if seg_spec.shape[-2] != 256 or seg_spec.shape[-1] != 384:
            seg_spec = F.interpolate(seg_spec, size=(256, 384),
                                      mode='bilinear', align_corners=False)
        # ImageNet normalization (values are already in [0,1] range from ToTensor)
        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        seg_spec = (seg_spec - mean) / std

        seg_mfcc_norm = F.normalize(seg_mfcc, p=2, dim=2)

        # Spectrogram
        audio_spec, _ = self.alexnet_model(seg_spec)
        audio_spec = audio_spec.reshape(audio_spec.shape[0], audio_spec.shape[1], -1)
        audio_spec_ = torch.flatten(audio_spec, 1)
        audio_spec_d = self.post_spec_dropout(audio_spec_)
        audio_spec_p = F.relu(self.post_spec_layer(audio_spec_d), inplace=False)

        # MFCC
        audio_mfcc_out, _ = self.lstm_mfcc(seg_mfcc_norm)
        audio_mfcc_ = torch.flatten(audio_mfcc_out, 1)
        audio_mfcc_d = self.post_mfcc_dropout(audio_mfcc_)
        audio_mfcc_p = F.relu(self.post_mfcc_layer(audio_mfcc_d), inplace=False)

        # Spec+MFCC -> attention weights for Wav2Vec
        spec_mfcc = torch.cat([audio_spec_p, audio_mfcc_p], dim=-1)
        att_d = self.post_spec_mfcc_att_dropout(spec_mfcc)
        att_logits = self.post_spec_mfcc_att_layer(att_d)

        # Wav2Vec
        wav_hidden = self.wav2vec2_model(seg_audio.to(device)).last_hidden_state
        if att_logits.shape[-1] != wav_hidden.shape[1]:
            att_logits = F.interpolate(
                att_logits.unsqueeze(1),
                size=wav_hidden.shape[1],
                mode='linear',
                align_corners=False
            ).squeeze(1)
        att_weights = F.softmax(att_logits, dim=-1).unsqueeze(1)
        audio_wav = torch.matmul(att_weights, wav_hidden)
        audio_wav = audio_wav.reshape(audio_wav.shape[0], -1)
        audio_wav_d = self.post_wav_dropout(audio_wav)
        audio_wav_p = F.relu(self.post_wav_layer(audio_wav_d), inplace=False)

        # Fuse three branches
        audio_att = torch.cat([audio_spec_p, audio_mfcc_p, audio_wav_p], dim=-1)
        audio_att_d = self.post_att_dropout(audio_att)
        h_seg = F.relu(self.post_att_layer_1(audio_att_d), inplace=False)
        h_seg_d = self.post_att_dropout(h_seg)
        h_seg = F.relu(self.post_att_layer_2(h_seg_d), inplace=False)

        return h_seg  # [batch, 128]


# =============================================================================
# Attention Pooling
# =============================================================================

class AttentionPooling(nn.Module):
    """
    Self-attention pooling over segments: h_a = sum_i a_i * h_seg_i
    a_i = softmax(v^T tanh(W h_seg_i) + mask_bias_i)
    """
    def __init__(self, dim=128):
        super().__init__()
        self.W = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, 1)

    def forward(self, h_seg, seg_mask):
        """
        Args:
            h_seg:     [B, K_max, D]
            seg_mask:  [B, K_max]  1=valid, 0=padding

        Returns:
            h_a: [B, D] pooled utterance-level audio embedding
        """
        # Compute attention scores
        energy = self.v(torch.tanh(self.W(h_seg))).squeeze(-1)  # [B, K_max]

        # Mask padding positions
        mask_value = -1e9
        energy = energy.masked_fill(seg_mask == 0, mask_value)

        # Softmax + weighted sum
        attn_weights = F.softmax(energy, dim=1)  # [B, K_max]
        h_a = torch.sum(attn_weights.unsqueeze(-1) * h_seg, dim=1)  # [B, D]

        return h_a


# =============================================================================
# Text Encoder (BERT frozen, projection only)
# =============================================================================

class TextEncoderTAU(nn.Module):
    """Text encoder: BERT features -> projection -> masked mean pooling."""
    def __init__(self, input_dim=768, hidden_dim=256, output_dim=128, dropout=0.1):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, text_features):
        """
        Args:
            text_features: [B, 768] pre-extracted BERT [CLS] features
        Returns:
            h_t: [B, output_dim]
        """
        return self.projection(text_features)


# =============================================================================
# Gaussian Projection Head
# =============================================================================

class GaussianHead(nn.Module):
    """Outputs mu and logvar for uncertainty modeling."""
    def __init__(self, input_dim, output_dim, var_min=1e-4, var_max=10.0):
        super().__init__()
        self.mu_head = nn.Linear(input_dim, output_dim)
        self.raw_var_head = nn.Linear(input_dim, output_dim)
        self.var_min = var_min
        self.var_max = var_max

    def forward(self, x):
        """
        Returns:
            mu: [B, output_dim]
            var: [B, output_dim] clamped to [var_min, var_max]
        """
        mu = self.mu_head(x)
        raw_var = self.raw_var_head(x)
        var = F.softplus(raw_var) + self.var_min
        var = var.clamp(self.var_min, self.var_max)
        return mu, var


# =============================================================================
# Sample-level Uncertainty Fusion
# =============================================================================

class UncertaintyFusion(nn.Module):
    """
    Precision-weighted uncertainty fusion.
    Lower variance gives a modality a larger per-dimension fusion weight.
    """
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, mu_a, var_a, mu_t, var_t):
        """
        Returns:
            mu_f: [B, D] fused features
            w_a:  [B, 1] audio weight
            w_t:  [B, 1] text weight
        """
        precision_a = 1.0 / (var_a + self.eps)
        precision_t = 1.0 / (var_t + self.eps)
        precision_sum = precision_a + precision_t + self.eps

        weight_a_vec = precision_a / precision_sum
        weight_t_vec = precision_t / precision_sum
        mu_f = weight_a_vec * mu_a + weight_t_vec * mu_t

        w_a = weight_a_vec.mean(dim=1, keepdim=True)
        w_t = weight_t_vec.mean(dim=1, keepdim=True)

        return mu_f, w_a, w_t


# =============================================================================
# TAU-CA-MSER Main Model
# =============================================================================

class TextAudioSERModel(nn.Module):
    """
    TAU-CA-MSER: Text-Audio multimodal SER with contrastive alignment
    and uncertainty-aware fusion.
    """

    def __init__(self, num_classes=4,
                 wav2vec2_path=None,
                 text_dim=768,
                 hidden_dim=128,
                 align_dim=128,
                 clip_temperature=0.07,
                 freeze_wav2vec2=False):
        super().__init__()

        if wav2vec2_path is None:
            wav2vec2_path = "/data/yxf/CA-MSER-BERT/features_extraction/pretrained_model/wav2vec2-base-960h"

        self.hidden_dim = hidden_dim

        # --- Audio ---
        self.audio_encoder = AudioSegmentEncoder(
            wav2vec2_path=wav2vec2_path,
            freeze_wav2vec2=freeze_wav2vec2
        )
        self.audio_pool = AttentionPooling(dim=hidden_dim)

        # --- Text ---
        self.text_encoder = TextEncoderTAU(input_dim=text_dim, hidden_dim=256, output_dim=hidden_dim)

        # --- Alignment heads (for CLIP) ---
        self.align_audio = nn.Linear(hidden_dim, align_dim)
        self.align_text = nn.Linear(hidden_dim, align_dim)

        # --- Gaussian heads (for uncertainty) ---
        self.gaussian_audio = GaussianHead(hidden_dim, hidden_dim)
        self.gaussian_text = GaussianHead(hidden_dim, hidden_dim)

        # --- Uncertainty fusion ---
        self.fusion = UncertaintyFusion(hidden_dim)

        # --- Classifiers ---
        # Utterance-level: fusion + audio + text
        self.classifier_fusion = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, num_classes)
        )
        self.classifier_audio_utt = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, num_classes)
        )
        self.classifier_text = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, num_classes)
        )
        # Segment-level auxiliary
        self.classifier_seg = nn.Linear(hidden_dim, num_classes)

        self.clip_temperature = clip_temperature
        self.num_classes = num_classes

    def forward(self, seg_spec, seg_mfcc, seg_audio, seg_mask, text_features,
                return_clip=False, return_contrastive=False,
                drop_audio=False, drop_text=False,
                p_drop_audio=0.0, p_drop_text=0.0):
        """
        Args:
            seg_spec:      [B, K_max, C, F, T]
            seg_mfcc:      [B, K_max, 300, 40]
            seg_audio:     [B, K_max, 48000]
            seg_mask:      [B, K_max]
            text_features: [B, 768]
            drop_audio: if True, zero out audio for modality dropout
            drop_text:  if True, zero out text for modality dropout
            p_drop_audio/text: per-sample modality dropout probabilities
        """
        B, K_max = seg_spec.shape[0], seg_spec.shape[1]
        device = seg_spec.device

        # ===================== Audio Encoding =====================
        # Flatten B*K_max segments
        spec_flat = seg_spec.reshape(-1, *seg_spec.shape[2:])   # [B*K, 3, 256, 384]
        mfcc_flat = seg_mfcc.reshape(-1, *seg_mfcc.shape[2:])   # [B*K, 300, 40]
        audio_flat = seg_audio.reshape(-1, *seg_audio.shape[2:]) # [B*K, 48000]

        # Only run encoder on valid segments
        valid_mask_flat = seg_mask.reshape(-1).bool()  # [B*K]
        valid_count = valid_mask_flat.sum().item()

        if valid_count > 0:
            # Select only valid segments
            h_seg_valid = self.audio_encoder(
                spec_flat[valid_mask_flat],
                mfcc_flat[valid_mask_flat],
                audio_flat[valid_mask_flat]
            )  # [N_valid, D]

            # Scatter back to padded tensor
            h_seg = torch.zeros(B * K_max, self.hidden_dim, device=device)
            h_seg[valid_mask_flat] = h_seg_valid
        else:
            h_seg = torch.zeros(B * K_max, self.hidden_dim, device=device)

        h_seg = h_seg.reshape(B, K_max, -1)  # [B, K_max, D]

        # Segment auxiliary classifier
        seg_logits = self.classifier_seg(h_seg)  # [B, K_max, 4]

        # Attention pooling -> utterance audio
        h_a = self.audio_pool(h_seg, seg_mask)  # [B, D]

        # ===================== Text Encoding =====================
        h_t = self.text_encoder(text_features)  # [B, D]

        # CLIP alignment and auxiliary classifiers should see complete modalities.
        h_a_full = h_a
        h_t_full = h_t

        # ===================== CLIP Alignment =====================
        z_a = F.normalize(self.align_audio(h_a_full), p=2, dim=1)  # [B, align_dim]
        z_t = F.normalize(self.align_text(h_t_full), p=2, dim=1)  # [B, align_dim]

        clip_loss = torch.tensor(0.0, device=device)
        if return_clip and B > 1:
            sim = torch.matmul(z_a, z_t.T) / self.clip_temperature  # [B, B]
            loss_a2t = F.cross_entropy(sim, torch.arange(B, device=device))
            loss_t2a = F.cross_entropy(sim.T, torch.arange(B, device=device))
            clip_loss = 0.5 * (loss_a2t + loss_t2a)

        # ===================== Modality Dropout =====================
        audio_keep = None
        text_keep = None
        if self.training and (p_drop_audio > 0.0 or p_drop_text > 0.0):
            audio_keep = (torch.rand(B, 1, device=device) >= p_drop_audio).to(h_a.dtype)
            text_keep = (torch.rand(B, 1, device=device) >= p_drop_text).to(h_t.dtype)
            both_dropped = (audio_keep == 0) & (text_keep == 0)
            text_keep = torch.where(both_dropped, torch.ones_like(text_keep), text_keep)
            h_a = h_a * audio_keep
            h_t = h_t * text_keep

        if drop_audio:
            h_a = torch.zeros_like(h_a)
        if drop_text:
            h_t = torch.zeros_like(h_t)

        # ===================== Gaussian Projection =====================
        mu_a, var_a = self.gaussian_audio(h_a)  # [B, D], [B, D]
        mu_t, var_t = self.gaussian_text(h_t)  # [B, D], [B, D]
        if audio_keep is not None:
            mu_a = mu_a * audio_keep
            var_a = torch.where(audio_keep == 0, torch.full_like(var_a, 10.0), var_a)
        if text_keep is not None:
            mu_t = mu_t * text_keep
            var_t = torch.where(text_keep == 0, torch.full_like(var_t, 10.0), var_t)

        # ===================== Uncertainty Fusion =====================
        mu_f, w_a, w_t = self.fusion(mu_a, var_a, mu_t, var_t)  # [B, D], [B,1], [B,1]

        # ===================== Classification =====================
        logits_fusion = self.classifier_fusion(mu_f)
        logits_audio_utt = self.classifier_audio_utt(h_a_full)
        logits_text = self.classifier_text(h_t_full)

        # ===================== KL Regularization =====================
        kl_loss = torch.tensor(0.0, device=device)
        if self.training:
            kl_a = 0.5 * (var_a + mu_a.pow(2) - var_a.log() - 1).mean()
            kl_t = 0.5 * (var_t + mu_t.pow(2) - var_t.log() - 1).mean()
            kl_loss = kl_a + kl_t

        output = {
            'M': logits_fusion,           # Main fusion output
            'A': logits_audio_utt,        # Audio utterance auxiliary
            'T': logits_text,             # Text auxiliary
            'S': seg_logits,              # Segment auxiliary [B, K_max, 4]
            'mu_a': mu_a,
            'var_a': var_a,
            'mu_t': mu_t,
            'var_t': var_t,
            'weight_a': w_a,
            'weight_t': w_t,
            'z_a': z_a,
            'z_t': z_t,
            'clip_loss': clip_loss,
            'kl_loss': kl_loss,
            'logits': logits_fusion,      # alias for backward compatibility
        }

        return output
