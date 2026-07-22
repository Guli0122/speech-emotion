"""
AIO -- All Model in One
"""
# import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import  Wav2Vec2Model
from models.ser_spec import SER_AlexNet
from models.text_encoder import TextEncoder
from models.contrastive_module import ProjectionHead, CrossModalContrastiveLoss


# __all__ = ['Ser_Model']
class Ser_Model(nn.Module):
    def __init__(self):
        super(Ser_Model, self).__init__()

        # CNN for Spectrogram
        self.alexnet_model = SER_AlexNet(num_classes=4, in_ch=3, pretrained=True)

        self.post_spec_dropout = nn.Dropout(p=0.1)
        self.post_spec_layer = nn.Linear(9216, 128) # 9216 for cnn, 32768 for ltsm s, 65536 for lstm l

        # LSTM for MFCC
        self.lstm_mfcc = nn.LSTM(input_size=40, hidden_size=256, num_layers=2, batch_first=True, dropout=0.5,bidirectional = True) # bidirectional = True

        self.post_mfcc_dropout = nn.Dropout(p=0.1)
        self.post_mfcc_layer = nn.Linear(153600, 128) # 40 for attention and 8064 for conv, 32768 for cnn-lstm, 38400 for lstm

        # Spectrogram + MFCC
        self.post_spec_mfcc_att_dropout = nn.Dropout(p=0.1)
        self.post_spec_mfcc_att_layer = nn.Linear(256, 149) # 9216 for cnn, 32768 for ltsm s, 65536 for lstm l

        # WAV2VEC 2.0
        self.wav2vec2_model = Wav2Vec2Model.from_pretrained("/data/yxf/CA-MSER-BERT/features_extraction/pretrained_model/wav2vec2-base-960h")

        self.post_wav_dropout = nn.Dropout(p=0.1)
        self.post_wav_layer = nn.Linear(768, 128) # 512 for 1 and 768 for 2

        # Combination
        self.post_att_dropout = nn.Dropout(p=0.1)
        self.post_att_layer_1 = nn.Linear(384, 128)
        self.post_att_layer_2 = nn.Linear(128, 128)
        self.post_att_layer_3 = nn.Linear(128, 4)


    def forward(self, audio_spec, audio_mfcc, audio_wav):

        # audio_spec: [batch, 3, 256, 384]
        # audio_mfcc: [batch, 300, 40]
        # audio_wav: [32, 48000]

        audio_mfcc = F.normalize(audio_mfcc, p=2, dim=2)

        # spectrogram - SER_CNN
        audio_spec, output_spec_t = self.alexnet_model(audio_spec) # [batch, 256, 6, 6], []
        audio_spec = audio_spec.reshape(audio_spec.shape[0], audio_spec.shape[1], -1) # [batch, 256, 36]

        # audio -- MFCC with BiLSTM
        audio_mfcc, _ = self.lstm_mfcc(audio_mfcc) # [batch, 300, 512]

        audio_spec_ = torch.flatten(audio_spec, 1) # [batch, 9216]
        audio_spec_d = self.post_spec_dropout(audio_spec_) # [batch, 9216]
        audio_spec_p = F.relu(self.post_spec_layer(audio_spec_d), inplace=False) # [batch, 128]

        #+ audio_mfcc = self.att(audio_mfcc)
        audio_mfcc_ = torch.flatten(audio_mfcc, 1) # [batch, 153600]
        audio_mfcc_att_d = self.post_mfcc_dropout(audio_mfcc_) # [batch, 153600]
        audio_mfcc_p = F.relu(self.post_mfcc_layer(audio_mfcc_att_d), inplace=False) # [batch, 128]


        # FOR WAV2VEC2.0 WEIGHTS
        spec_mfcc = torch.cat([audio_spec_p, audio_mfcc_p], dim=-1) # [batch, 256]
        audio_spec_mfcc_att_d = self.post_spec_mfcc_att_dropout(spec_mfcc)# [batch, 256]
        audio_spec_mfcc_att_p = F.relu(self.post_spec_mfcc_att_layer(audio_spec_mfcc_att_d), inplace=False)# [batch, 149]
        audio_spec_mfcc_att_p = audio_spec_mfcc_att_p.reshape(audio_spec_mfcc_att_p.shape[0], 1, -1)# [batch, 1, 149]
        #+ audio_spec_mfcc_att_2 = F.softmax(audio_spec_mfcc_att_1, dim=2)

        # wav2vec 2.0
        audio_wav = self.wav2vec2_model(audio_wav).last_hidden_state # [batch, 149, 768]
        audio_wav = torch.matmul(audio_spec_mfcc_att_p, audio_wav) # [batch, 1, 768]
        audio_wav = audio_wav.reshape(audio_wav.shape[0], -1) # [batch, 768]
        #audio_wav = torch.mean(audio_wav, dim=1)

        audio_wav_d = self.post_wav_dropout(audio_wav) # [batch, 768]
        audio_wav_p = F.relu(self.post_wav_layer(audio_wav_d), inplace=False) # [batch, 768]

        ## combine()
        audio_att = torch.cat([audio_spec_p, audio_mfcc_p, audio_wav_p], dim=-1)  # [batch, 384]
        audio_att_d_1 = self.post_att_dropout(audio_att) # [batch, 384]
        audio_att_1 = F.relu(self.post_att_layer_1(audio_att_d_1), inplace=False) # [batch, 128]
        audio_att_d_2 = self.post_att_dropout(audio_att_1) # [batch, 128]
        audio_att_2 = F.relu(self.post_att_layer_2(audio_att_d_2), inplace=False)  # [batch, 128]
        output_att = self.post_att_layer_3(audio_att_2) # [batch, 4]


        output = {
            'F1': audio_wav_p,
            'F2': audio_att_1,
            'F3': audio_att_2,
            'F4': output_att,
            'M': output_att
        }


        return output


class Ser_Model_TextOnly(nn.Module):
    """Text-only baseline using the BERT features stored in the PKL file."""

    def __init__(self, text_dim=768, hidden_dim=128, num_classes=4):
        super(Ser_Model_TextOnly, self).__init__()
        self.text_encoder = TextEncoder(
            input_dim=text_dim,
            hidden_dim=256,
            output_dim=hidden_dim,
        )
        self.text_classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, text_features):
        text_repr = self.text_encoder(text_features)
        text_logits = self.text_classifier(text_repr)
        return {
            'F4': text_logits,
            'M': text_logits,
            'T': text_logits,
            'logits': text_logits,
            'text_fused': text_repr,
        }


class Ser_Model_MultiModal(nn.Module):
    """
    Multi-modal SER model with audio + text + cross-modal contrastive learning.

    Adds text modality with BERT encoder and implements InfoNCE contrastive loss
    for audio-text semantic alignment.
    """
    def __init__(self, wav2vec2_path="/data/yxf/CA-MSER-BERT/features_extraction/pretrained_model/wav2vec2-base-960h"):
        super(Ser_Model_MultiModal, self).__init__()

        # === Audio encoders (same as original) ===
        # CNN for Spectrogram
        self.alexnet_model = SER_AlexNet(num_classes=4, in_ch=3, pretrained=True)
        self.post_spec_dropout = nn.Dropout(p=0.1)
        self.post_spec_layer = nn.Linear(9216, 128)

        # LSTM for MFCC
        self.lstm_mfcc = nn.LSTM(input_size=40, hidden_size=256, num_layers=2,
                                  batch_first=True, dropout=0.5, bidirectional=True)
        self.post_mfcc_dropout = nn.Dropout(p=0.1)
        self.post_mfcc_layer = nn.Linear(153600, 128)

        # Spectrogram + MFCC attention
        self.post_spec_mfcc_att_dropout = nn.Dropout(p=0.1)
        self.post_spec_mfcc_att_layer = nn.Linear(256, 149)

        # WAV2VEC 2.0
        self.wav2vec2_model = Wav2Vec2Model.from_pretrained(wav2vec2_path)
        self.post_wav_dropout = nn.Dropout(p=0.1)
        self.post_wav_layer = nn.Linear(768, 128)

        # === Audio fusion (same as original) ===
        self.post_att_dropout = nn.Dropout(p=0.1)
        self.post_att_layer_1 = nn.Linear(384, 128)
        self.post_att_layer_2 = nn.Linear(128, 128)
        self.post_att_layer_3 = nn.Linear(128, 4)

        # === Text encoder (NEW) ===
        self.text_encoder = TextEncoder(input_dim=768, hidden_dim=256, output_dim=128)

        # === Projection heads for contrastive learning (NEW) ===
        self.audio_spec_proj = ProjectionHead(input_dim=128, output_dim=128)
        self.audio_mfcc_proj = ProjectionHead(input_dim=128, output_dim=128)
        self.audio_wav_proj = ProjectionHead(input_dim=128, output_dim=128)
        self.text_proj = ProjectionHead(input_dim=128, output_dim=128)

        # === Contrastive loss (NEW) ===
        self.contrastive_loss = CrossModalContrastiveLoss(temperature=0.07)

    def forward(self, audio_spec, audio_mfcc, audio_wav, text_features, return_contrastive=False):
        """
        Args:
            audio_spec: [batch, 3, 256, 384]
            audio_mfcc: [batch, 300, 40]
            audio_wav: [batch, 48000]
            text_features: [batch, 768] pre-extracted BERT [CLS] features
            return_contrastive: if True, also compute and return contrastive loss
        """
        # === Audio encoding (same logic as original) ===
        audio_mfcc_norm = F.normalize(audio_mfcc, p=2, dim=2)

        # Spectrogram - CNN
        audio_spec, _ = self.alexnet_model(audio_spec)
        audio_spec = audio_spec.reshape(audio_spec.shape[0], audio_spec.shape[1], -1)
        audio_spec_ = torch.flatten(audio_spec, 1)
        audio_spec_d = self.post_spec_dropout(audio_spec_)
        audio_spec_p = F.relu(self.post_spec_layer(audio_spec_d), inplace=False)

        # MFCC - LSTM
        audio_mfcc_out, _ = self.lstm_mfcc(audio_mfcc_norm)
        audio_mfcc_ = torch.flatten(audio_mfcc_out, 1)
        audio_mfcc_d = self.post_mfcc_dropout(audio_mfcc_)
        audio_mfcc_p = F.relu(self.post_mfcc_layer(audio_mfcc_d), inplace=False)

        # Spectrogram + MFCC attention for Wav2Vec
        spec_mfcc = torch.cat([audio_spec_p, audio_mfcc_p], dim=-1)
        audio_spec_mfcc_att_d = self.post_spec_mfcc_att_dropout(spec_mfcc)
        audio_spec_mfcc_att_p = F.relu(self.post_spec_mfcc_att_layer(audio_spec_mfcc_att_d), inplace=False)
        audio_spec_mfcc_att_p = audio_spec_mfcc_att_p.reshape(audio_spec_mfcc_att_p.shape[0], 1, -1)

        # Wav2Vec
        audio_wav = self.wav2vec2_model(audio_wav).last_hidden_state
        audio_wav = torch.matmul(audio_spec_mfcc_att_p, audio_wav)
        audio_wav = audio_wav.reshape(audio_wav.shape[0], -1)
        audio_wav_d = self.post_wav_dropout(audio_wav)
        audio_wav_p = F.relu(self.post_wav_layer(audio_wav_d), inplace=False)

        # === Audio fusion ===
        audio_att = torch.cat([audio_spec_p, audio_mfcc_p, audio_wav_p], dim=-1)
        audio_att_d_1 = self.post_att_dropout(audio_att)
        audio_att_1 = F.relu(self.post_att_layer_1(audio_att_d_1), inplace=False)
        audio_att_d_2 = self.post_att_dropout(audio_att_1)
        audio_att_2 = F.relu(self.post_att_layer_2(audio_att_d_2), inplace=False)
        output_att = self.post_att_layer_3(audio_att_2)

        # === Text encoding ===
        text_p = self.text_encoder(text_features)  # [batch, 128]

        output = {
            'logits': output_att,
            'audio_spec_p': audio_spec_p,
            'audio_mfcc_p': audio_mfcc_p,
            'audio_wav_p': audio_wav_p,
            'audio_fused': audio_att_2,
            'text_p': text_p,
            'F4': output_att,
            'M': output_att
        }

        # === Contrastive learning ===
        if return_contrastive:
            # Project to contrastive space and normalize
            audio_spec_proj = self.audio_spec_proj(audio_spec_p)
            audio_mfcc_proj = self.audio_mfcc_proj(audio_mfcc_p)
            audio_wav_proj = self.audio_wav_proj(audio_wav_p)
            text_proj = self.text_proj(text_p)

            # Compute contrastive loss
            cont_loss = self.contrastive_loss(audio_wav_proj, text_proj)
            output['contrastive_loss'] = cont_loss

        return output


class GaussianHead(nn.Module):
    """Project a deterministic feature into a diagonal Gaussian."""

    def __init__(self, input_dim=128, output_dim=128, var_min=1e-4, var_max=10.0):
        super(GaussianHead, self).__init__()
        self.mu_head = nn.Linear(input_dim, output_dim)
        self.var_head = nn.Linear(input_dim, output_dim)
        self.var_min = var_min
        self.var_max = var_max

    def forward(self, x):
        mu = self.mu_head(x)
        var = F.softplus(self.var_head(x)) + self.var_min
        var = torch.clamp(var, min=self.var_min, max=self.var_max)
        return mu, var


class PrecisionFusion(nn.Module):
    """Uncertainty-aware precision-weighted fusion."""

    def __init__(self, eps=1e-6):
        super(PrecisionFusion, self).__init__()
        self.eps = eps

    def forward(self, mu_audio, var_audio, mu_text, var_text):
        precision_audio = 1.0 / (var_audio + self.eps)
        precision_text = 1.0 / (var_text + self.eps)
        precision_sum = precision_audio + precision_text + self.eps

        weight_audio = precision_audio / precision_sum
        weight_text = precision_text / precision_sum
        fused = weight_audio * mu_audio + weight_text * mu_text

        return fused, weight_audio.mean(dim=1, keepdim=True), weight_text.mean(dim=1, keepdim=True)


class Ser_Model_A5Full(nn.Module):
    """
    A5 Full model built on top of the original CA-MSER segment-level pipeline.

    The audio branch is intentionally kept close to the original Ser_Model:
    spectrogram CNN, MFCC BiLSTM, Wav2Vec2 with spec-MFCC attention, and the
    original segment-level audio classifier. Text features are pre-extracted
    BERT [CLS] embeddings stored in the pkl file and expanded to segments by
    data_utils.SERDataset.
    """

    def __init__(self,
                 wav2vec2_path="/data/yxf/CA-MSER-BERT/features_extraction/pretrained_model/wav2vec2-base-960h",
                 text_dim=768,
                 hidden_dim=128,
                 num_classes=4,
                 temperature=0.07,
                 freeze_wav2vec2=False,
                 softmax_wav_attention=False,
                 fusion_delta_scale=1.0,
                 fusion_mode='uncertainty'):
        super(Ser_Model_A5Full, self).__init__()

        if fusion_mode not in ('deterministic', 'uncertainty'):
            raise ValueError(
                "fusion_mode must be 'deterministic' or 'uncertainty'")

        self.hidden_dim = hidden_dim
        self.softmax_wav_attention = softmax_wav_attention
        self.fusion_delta_scale = fusion_delta_scale
        self.fusion_mode = fusion_mode

        # === Original CA-MSER audio branches ===
        self.alexnet_model = SER_AlexNet(num_classes=num_classes, in_ch=3, pretrained=True)

        self.post_spec_dropout = nn.Dropout(p=0.1)
        self.post_spec_layer = nn.Linear(9216, hidden_dim)

        self.lstm_mfcc = nn.LSTM(input_size=40, hidden_size=256, num_layers=2,
                                  batch_first=True, dropout=0.5, bidirectional=True)
        self.post_mfcc_dropout = nn.Dropout(p=0.1)
        self.post_mfcc_layer = nn.Linear(153600, hidden_dim)

        self.post_spec_mfcc_att_dropout = nn.Dropout(p=0.1)
        self.post_spec_mfcc_att_layer = nn.Linear(hidden_dim * 2, 149)

        self.wav2vec2_model = Wav2Vec2Model.from_pretrained(wav2vec2_path)
        if freeze_wav2vec2:
            for param in self.wav2vec2_model.parameters():
                param.requires_grad = False

        self.post_wav_dropout = nn.Dropout(p=0.1)
        self.post_wav_layer = nn.Linear(768, hidden_dim)

        self.post_att_dropout = nn.Dropout(p=0.1)
        self.post_att_layer_1 = nn.Linear(hidden_dim * 3, hidden_dim)
        self.post_att_layer_2 = nn.Linear(hidden_dim, hidden_dim)
        self.post_att_layer_3 = nn.Linear(hidden_dim, num_classes)

        # === Text and cross-modal heads ===
        self.text_encoder = TextEncoder(input_dim=text_dim, hidden_dim=256, output_dim=hidden_dim)
        self.audio_projector = ProjectionHead(input_dim=hidden_dim, hidden_dim=hidden_dim, output_dim=hidden_dim)
        self.text_projector = ProjectionHead(input_dim=hidden_dim, hidden_dim=hidden_dim, output_dim=hidden_dim)
        self.contrastive_loss = CrossModalContrastiveLoss(temperature=temperature)

        # === Uncertainty-aware fusion ===
        self.audio_gaussian = GaussianHead(input_dim=hidden_dim, output_dim=hidden_dim)
        self.text_gaussian = GaussianHead(input_dim=hidden_dim, output_dim=hidden_dim)
        self.precision_fusion = PrecisionFusion()

        self.text_classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, num_classes)
        )
        self.fusion_classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, num_classes)
        )
        nn.init.zeros_(self.fusion_classifier[1].weight)
        nn.init.zeros_(self.fusion_classifier[1].bias)

    def encode_audio(self, audio_spec, audio_mfcc, audio_wav):
        audio_mfcc = F.normalize(audio_mfcc, p=2, dim=2)

        audio_spec, _ = self.alexnet_model(audio_spec)
        audio_spec = audio_spec.reshape(audio_spec.shape[0], audio_spec.shape[1], -1)
        audio_spec = torch.flatten(audio_spec, 1)
        audio_spec = self.post_spec_dropout(audio_spec)
        audio_spec_p = F.relu(self.post_spec_layer(audio_spec), inplace=False)

        audio_mfcc, _ = self.lstm_mfcc(audio_mfcc)
        audio_mfcc = torch.flatten(audio_mfcc, 1)
        audio_mfcc = self.post_mfcc_dropout(audio_mfcc)
        audio_mfcc_p = F.relu(self.post_mfcc_layer(audio_mfcc), inplace=False)

        spec_mfcc = torch.cat([audio_spec_p, audio_mfcc_p], dim=-1)
        audio_spec_mfcc_att = self.post_spec_mfcc_att_dropout(spec_mfcc)
        audio_spec_mfcc_att = self.post_spec_mfcc_att_layer(audio_spec_mfcc_att)

        audio_wav_hidden = self.wav2vec2_model(audio_wav).last_hidden_state
        if audio_spec_mfcc_att.shape[-1] != audio_wav_hidden.shape[1]:
            audio_spec_mfcc_att = F.interpolate(
                audio_spec_mfcc_att.unsqueeze(1),
                size=audio_wav_hidden.shape[1],
                mode='linear',
                align_corners=False
            ).squeeze(1)
        if self.softmax_wav_attention:
            audio_spec_mfcc_att = F.softmax(audio_spec_mfcc_att, dim=-1)
        else:
            audio_spec_mfcc_att = F.relu(audio_spec_mfcc_att, inplace=False)
        audio_spec_mfcc_att = audio_spec_mfcc_att.reshape(audio_spec_mfcc_att.shape[0], 1, -1)

        audio_wav_p = torch.matmul(audio_spec_mfcc_att, audio_wav_hidden)
        audio_wav_p = audio_wav_p.reshape(audio_wav_p.shape[0], -1)
        audio_wav_p = self.post_wav_dropout(audio_wav_p)
        audio_wav_p = F.relu(self.post_wav_layer(audio_wav_p), inplace=False)

        audio_att = torch.cat([audio_spec_p, audio_mfcc_p, audio_wav_p], dim=-1)
        audio_att = self.post_att_dropout(audio_att)
        audio_att_1 = F.relu(self.post_att_layer_1(audio_att), inplace=False)
        audio_att_1 = self.post_att_dropout(audio_att_1)
        audio_repr = F.relu(self.post_att_layer_2(audio_att_1), inplace=False)
        audio_logits = self.post_att_layer_3(audio_repr)

        return audio_spec_p, audio_mfcc_p, audio_wav_p, audio_repr, audio_logits

    def forward(self, audio_spec, audio_mfcc, audio_wav, text_features,
                return_contrastive=False, positive_mask=None):
        audio_spec_p, audio_mfcc_p, audio_wav_p, audio_repr, audio_logits = self.encode_audio(
            audio_spec, audio_mfcc, audio_wav)

        text_repr = self.text_encoder(text_features)
        text_logits = self.text_classifier(text_repr)

        mu_audio, var_audio = self.audio_gaussian(audio_repr)
        mu_text, var_text = self.text_gaussian(text_repr)
        if self.fusion_mode == 'uncertainty':
            fused_repr, weight_audio, weight_text = self.precision_fusion(
                mu_audio, var_audio, mu_text, var_text)
        else:
            fused_repr = 0.5 * (audio_repr + text_repr)
            weight_audio = audio_repr.new_full((audio_repr.shape[0], 1), 0.5)
            weight_text = text_repr.new_full((text_repr.shape[0], 1), 0.5)
        fusion_delta = self.fusion_classifier(fused_repr)
        fusion_logits = audio_logits + self.fusion_delta_scale * fusion_delta

        audio_proj = self.audio_projector(audio_repr)
        text_proj = self.text_projector(text_repr)

        cont_loss = audio_repr.new_tensor(0.0)
        if return_contrastive:
            cont_loss = self.contrastive_loss(audio_proj, text_proj, positive_mask)

        kl_audio = 0.5 * (var_audio + mu_audio.pow(2) - var_audio.log() - 1).mean()
        kl_text = 0.5 * (var_text + mu_text.pow(2) - var_text.log() - 1).mean()
        kl_loss = kl_audio + kl_text

        return {
            'F1': audio_wav_p,
            'F2': audio_spec_p,
            'F3': audio_mfcc_p,
            'F4': fusion_logits,
            'M': fusion_logits,
            'A': audio_logits,
            'T': text_logits,
            'fusion_delta': fusion_delta,
            'logits': fusion_logits,
            'audio_fused': audio_repr,
            'text_fused': text_repr,
            'mu_audio': mu_audio,
            'var_audio': var_audio,
            'mu_text': mu_text,
            'var_text': var_text,
            'weight_a': weight_audio,
            'weight_t': weight_text,
            'z_audio': audio_proj,
            'z_text': text_proj,
            'contrastive_loss': cont_loss,
            'kl_loss': kl_loss
        }
