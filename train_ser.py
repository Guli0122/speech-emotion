import sys
import argparse
import pickle
from data_utils import SERDataset, text_audio_collate_fn, build_text_audio_datasets
from data_utils import TrainDataset, TestDataset
import torch
import numpy as np
from models.ser_model import (
    Ser_Model,
    Ser_Model_A5Full,
    Ser_Model_MultiModal,
    Ser_Model_TextOnly,
)
from models.ser_text_audio_model import TextAudioSERModel
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as f
import os
import random
from tqdm import tqdm
from collections import Counter, defaultdict
from torch.backends import cudnn
import time


def main(args):
    params = {
        'ser_task': 'SLM',
        'repeat_idx': args.repeat_idx,
        'val_id': args.val_id,
        'test_id': args.test_id,
        'num_epochs': args.num_epochs,
        'early_stop': args.early_stop,
        'min_epochs': args.min_epochs,
        'batch_size': args.batch_size,
        'lr': args.lr,
        'random_seed': args.seed,
        'use_gpu': args.gpu,
        'gpu_ids': args.gpu_ids,
        'save_label': args.save_label,
        'oversampling': args.oversampling,
        'pretrained': args.pretrained,
        'multimodal': args.multimodal,
        'contrastive_weight': args.contrastive_weight,
        'wav2vec2_path': args.wav2vec2_path,
        'use_text_model': args.use_text_model,
        'text_only': args.text_only,
        'text_model_name': args.text_model_name,
        'text_version': args.text_version,
        'lambda_clip': args.lambda_clip,
        'beta_audio': args.beta_audio,
        'beta_text': args.beta_text,
        'beta_seg': args.beta_seg,
        'lambda_kl': args.lambda_kl,
        'clip_temperature': args.clip_temperature,
        'head_lr_multiplier': args.head_lr_multiplier,
        'fusion_delta_scale': args.fusion_delta_scale,
        'fusion_mode': args.fusion_mode,
        'p_drop_audio': args.p_drop_audio,
        'p_drop_text': args.p_drop_text,
        'max_seg_per_utt': args.max_seg_per_utt,
        'freeze_wav2vec2': args.freeze_wav2vec2,
        'diagnose_a5_branches': args.diagnose_a5_branches,
        'class_weight_mode': args.class_weight_mode,
        'label_aware_contrastive': args.label_aware_contrastive,
        'softmax_wav_attention': args.softmax_wav_attention,
        'disable_text_if_constant': args.disable_text_if_constant,
    }

    print('*' * 40)
    print(f"\nPARAMETERS:\n")
    print('*' * 40)
    print('\n')
    for key in params:
        print(f'{key:>15}: {params[key]}')
    print('*' * 40)
    print('\n')

    seed_everything(params['random_seed'])

    with open(args.features_file, "rb") as fin:
        features_data = pickle.load(fin)

    # Keep the original CA-MSER segment-level training and utterance-level
    # aggregation as the experimental basis. When --use_text_model is set, the
    # A5 Full model consumes the text features expanded to segments by SERDataset.
    ser_dataset = SERDataset(features_data,
                              val_speaker_id=args.val_id,
                              test_speaker_id=args.test_id,
                              oversample=args.oversampling)
    train_stat = train(ser_dataset, params, save_label=args.save_label)

    return train_stat


def parse_arguments(argv):
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Train a SER model on IEMOCAP.")

    parser.add_argument('features_file', type=str)
    parser.add_argument('--repeat_idx', type=str, default='0')
    parser.add_argument('--val_id', type=str, default='1F')
    parser.add_argument('--test_id', type=str, default='1M')
    parser.add_argument('--num_epochs', type=int, default=100)
    parser.add_argument('--early_stop', type=int, default=8)
    parser.add_argument('--min_epochs', type=int, default=20,
        help='Minimum epochs before early stopping is allowed.')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.0001)
    parser.add_argument('--seed', type=int, default=100)
    parser.add_argument('--gpu', type=int, default=1)
    parser.add_argument('--gpu_ids', nargs='+', default=['0'])
    parser.add_argument('--save_label', type=str, default=None)
    parser.add_argument('--oversampling', action='store_true')
    parser.add_argument('--pretrained', action='store_true')
    parser.add_argument('--multimodal', action='store_true')
    parser.add_argument('--contrastive_weight', type=float, default=0.1)
    parser.add_argument('--wav2vec2_path', type=str, default=None)

    # A5Full parameters
    parser.add_argument('--use_text_model', action='store_true',
        help='Use the original-protocol A5Full audio-text model.')
    parser.add_argument('--text_only', action='store_true',
        help='Train the text-only ablation on the BERT features stored in the PKL.')
    parser.add_argument('--text_model_name', type=str,
        default='/data/yxf/CA-MSER-BERT/features_extraction/pretrained_model/bert-base-uncased')
    parser.add_argument('--text_version', type=str, default='clean')
    parser.add_argument('--lambda_clip', type=float, default=0.1)
    parser.add_argument('--beta_audio', type=float, default=0.2)
    parser.add_argument('--beta_text', type=float, default=0.2)
    parser.add_argument('--beta_seg', type=float, default=0.1)
    parser.add_argument('--lambda_kl', type=float, default=0.0001)
    parser.add_argument('--clip_temperature', type=float, default=0.07)
    parser.add_argument('--head_lr_multiplier', type=float, default=10.0,
        help='Learning-rate multiplier for newly added A5 text/alignment/fusion heads.')
    parser.add_argument('--fusion_delta_scale', type=float, default=1.0,
        help='Scale for A5 text/fusion residual added to audio logits.')
    parser.add_argument('--fusion_mode', type=str, default='uncertainty',
        choices=['deterministic', 'uncertainty'],
        help='Use equal-weight deterministic fusion or precision-weighted uncertainty fusion.')
    parser.add_argument('--p_drop_audio', type=float, default=0.1)
    parser.add_argument('--p_drop_text', type=float, default=0.1)
    parser.add_argument('--max_seg_per_utt', type=int, default=8,
        help='Legacy utterance-level A5 option; not used by the original-protocol A5Full path.')
    parser.add_argument('--freeze_wav2vec2', action='store_true',
        help='Freeze Wav2Vec2 parameters in the A5 full model.')
    parser.add_argument('--diagnose_a5_branches', action='store_true',
        help='For A5Full, print WA/UA for fusion, audio-only, and text-only logits during evaluation.')
    parser.add_argument('--class_weight_mode', type=str, default='none',
        choices=['none', 'inverse', 'inverse_sqrt'],
        help='Use train-set class weights for CE loss. inverse_sqrt is usually safer for WA/UA balance.')
    parser.add_argument('--label_aware_contrastive', action='store_true',
        help='Treat same-emotion audio/text pairs in the mini-batch as extra positives for A5 contrastive loss.')
    parser.add_argument('--softmax_wav_attention', action='store_true',
        help='Normalize A5 Wav2Vec time attention with softmax instead of unnormalized ReLU weights.')
    parser.add_argument('--disable_text_if_constant', action='store_true',
        help='If text features are constant, disable text losses and fusion residual for A5Full.')

    return parser.parse_args(argv)


# =============================================================================
# TAU-CA-MSER Training
# =============================================================================

def train_tau_ca_mser(features_data, params, save_label='default'):
    """Train TAU-CA-MSER: utterance-level multimodal model."""

    val_id = params['val_id']
    test_id = params['test_id']
    all_speakers = list(features_data.keys())

    train_speakers = [s for s in all_speakers if s not in [val_id, test_id]]
    print(f"Train speakers: {train_speakers}")
    print(f"Val speaker:   {val_id}")
    print(f"Test speaker:  {test_id}")

    # Build A5 datasets. The spectrogram scaler is fit on train speakers only;
    # validation/test keep all utterance segments deterministically.
    train_dataset, val_dataset, test_dataset, _ = build_text_audio_datasets(
        features_data,
        train_speaker_ids=train_speakers,
        val_speaker_id=val_id,
        test_speaker_id=test_id,
        max_train_seg_per_utt=params.get('max_seg_per_utt', 8),
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=params['batch_size'], shuffle=True,
        collate_fn=text_audio_collate_fn)
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=params['batch_size'], shuffle=False,
        collate_fn=text_audio_collate_fn)
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=params['batch_size'], shuffle=False,
        collate_fn=text_audio_collate_fn)

    # Device
    device = torch.device("cuda:0") if params['use_gpu'] == 1 and torch.cuda.is_available() else torch.device("cpu")
    print(f"Using device: {device}")

    # Model
    model = TextAudioSERModel(
        num_classes=4,
        wav2vec2_path=params.get('wav2vec2_path'),
        freeze_wav2vec2=params.get('freeze_wav2vec2', False),
    ).to(device)
    print(f"Trainable params: {count_parameters(model)}")

    # Weights
    lambda_clip = params.get('lambda_clip', 0.1)
    beta_audio = params.get('beta_audio', 0.2)
    beta_text = params.get('beta_text', 0.2)
    beta_seg = params.get('beta_seg', 0.1)
    lambda_kl = params.get('lambda_kl', 0.0001)
    p_drop_audio = params.get('p_drop_audio', 0.0)
    p_drop_text = params.get('p_drop_text', 0.0)

    # Optimizer
    optimizer = optim.AdamW(model.parameters(), lr=params['lr'])
    criterion_ce = nn.CrossEntropyLoss()

    loss_fmt = "{:.04f}"
    acc_fmt = "{:.02f}"
    best_val_acc = -1e8
    save_label = save_label or f"tau_ca_mser_val{val_id}_test{test_id}"
    save_path = save_label + '.pth'
    best_epoch = 0

    print("\nStart Training (TAU-CA-MSER)!!!\n")

    for epoch in range(params['num_epochs']):
        for param_group in optimizer.param_groups:
            current_lr = param_group['lr']

        model.train()
        total_loss = 0
        total_l_f = 0
        total_l_clip = 0
        total_w_a = 0
        total_w_t = 0

        with tqdm(train_loader) as td:
            for batch in td:
                optimizer.zero_grad()

                seg_spec = batch['seg_spec'].to(device)
                seg_mfcc = batch['seg_mfcc'].to(device)
                seg_audio = batch['seg_audio'].to(device)
                seg_mask = batch['seg_mask'].to(device)
                text_feat = batch['text_features'].to(device)
                labels = batch['label'].to(device)

                outputs = model(seg_spec, seg_mfcc, seg_audio, seg_mask, text_feat,
                                return_clip=True,
                                p_drop_audio=p_drop_audio,
                                p_drop_text=p_drop_text)

                B, K_max = seg_mask.shape

                # Segment loss (per-segment CE, only valid positions)
                seg_logits = outputs['S']  # [B, K_max, 4]
                labels_expanded = labels.unsqueeze(1).expand(-1, K_max)  # [B, K_max]
                valid_mask = seg_mask.bool()
                if valid_mask.any():
                    seg_loss = criterion_ce(seg_logits[valid_mask], labels_expanded[valid_mask])
                else:
                    seg_loss = torch.tensor(0.0, device=device)

                # Main + auxiliary losses
                l_f = criterion_ce(outputs['M'], labels)
                l_a = criterion_ce(outputs['A'], labels)
                l_t = criterion_ce(outputs['T'], labels)
                l_clip = outputs['clip_loss']
                l_kl = outputs['kl_loss']

                # Total
                l_total = (l_f + lambda_clip * l_clip +
                           beta_audio * l_a + beta_text * l_t +
                           beta_seg * seg_loss + lambda_kl * l_kl)

                l_total.backward()
                optimizer.step()

                total_loss += l_total.item()
                total_l_f += l_f.item()
                total_l_clip += l_clip.item()
                total_w_a += outputs['weight_a'].mean().item()
                total_w_t += outputs['weight_t'].mean().item()

                td.set_postfix(loss=f"{l_total.item():.4f}", clip=f"{l_clip.item():.3f}")

        # Validation
        with torch.no_grad():
            model.eval()
            val_preds = []
            val_labels_list = []
            val_loss = 0
            for batch in val_loader:
                labels = batch['label'].to(device)
                outputs = model(batch['seg_spec'].to(device),
                                batch['seg_mfcc'].to(device),
                                batch['seg_audio'].to(device),
                                batch['seg_mask'].to(device),
                                batch['text_features'].to(device))
                val_loss += criterion_ce(outputs['M'], labels).item()
                val_preds.extend(outputs['M'].argmax(dim=1).cpu().numpy())
                val_labels_list.extend(batch['label'].numpy())

            val_preds = np.array(val_preds)
            val_labels_arr = np.array(val_labels_list)
            val_wa = (val_preds == val_labels_arr).sum() / len(val_preds) * 100

            # UA
            class_acc = 0
            n_c = 0
            for c in range(4):
                mask = val_labels_arr == c
                if mask.sum() > 0:
                    class_acc += (val_preds[mask] == c).sum() / mask.sum()
                    n_c += 1
            val_ua = (class_acc / n_c * 100) if n_c > 0 else 0

            if val_wa + val_ua > best_val_acc:
                best_val_acc = val_wa + val_ua
                best_epoch = epoch
                torch.save(model.state_dict(), save_path)

        print(f"Epoch {epoch+1:3d} | Loss: {total_loss/len(train_loader):.4f} "
              f"L_f: {total_l_f/len(train_loader):.4f} L_clip: {total_l_clip/len(train_loader):.4f} "
              f"W_a: {total_w_a/len(train_loader):.3f} W_t: {total_w_t/len(train_loader):.3f} "
              f"ValLoss: {val_loss/len(val_loader):.4f} Val WA: {val_wa:.2f} UA: {val_ua:.2f} | Best: {best_epoch+1}")

        if (epoch + 1) >= params.get('min_epochs', 20) and epoch - best_epoch >= params['early_stop']:
            break

    # Test
    with torch.no_grad():
        model.load_state_dict(torch.load(save_path, map_location=device))
        model.eval()
        test_preds, test_labels = [], []
        test_loss = 0
        test_w_a = 0
        test_w_t = 0
        for batch in test_loader:
            labels = batch['label'].to(device)
            outputs = model(batch['seg_spec'].to(device),
                            batch['seg_mfcc'].to(device),
                            batch['seg_audio'].to(device),
                            batch['seg_mask'].to(device),
                            batch['text_features'].to(device))
            test_loss += criterion_ce(outputs['M'], labels).item()
            test_w_a += outputs['weight_a'].mean().item()
            test_w_t += outputs['weight_t'].mean().item()
            test_preds.extend(outputs['M'].argmax(dim=1).cpu().numpy())
            test_labels.extend(batch['label'].numpy())

        test_preds = np.array(test_preds)
        test_labels = np.array(test_labels)
        test_wa = (test_preds == test_labels).sum() / len(test_preds) * 100

        class_acc = 0
        n_c = 0
        for c in range(4):
            mask = test_labels == c
            if mask.sum() > 0:
                class_acc += (test_preds[mask] == c).sum() / mask.sum()
                n_c += 1
        test_ua = (class_acc / n_c * 100) if n_c > 0 else 0

        print("*" * 40)
        print(f"RESULTS ON TEST SET: Loss: {test_loss/len(test_loader):.4f} "
              f"WA: {test_wa:.2f}  UA: {test_ua:.2f} "
              f"W_a: {test_w_a/len(test_loader):.3f} W_t: {test_w_t/len(test_loader):.3f}")

    return (epoch, best_epoch, [], [], [], [], [], [],
            f"{test_loss/len(test_loader):.4f}", f"{test_wa:.2f}", f"{test_ua:.2f}", None)


# =============================================================================
# Original Training (Audio-only or old Multimodal) -- kept for backward compat
# =============================================================================

def test(mode, params, model, criterion_ce, test_dataset, batch_size, device,
         return_matrix=False, multimodal=False, a5full=False, text_only=False):
    total_loss = 0
    test_preds_segs = []
    branch_preds_segs = {'A': [], 'T': []} if a5full and params.get('diagnose_a5_branches', False) else None
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False)

    model.eval()

    with tqdm(test_loader) as td:
        for test_batch in td:
            test_labels_batch = test_batch['seg_label'].to(device, dtype=torch.long)

            if text_only:
                test_data_text_batch = test_batch['seg_text'].to(device).float()
                test_outputs = model(test_data_text_batch)
            else:
                test_data_spec_batch = test_batch['seg_spec'].to(device)
                test_data_mfcc_batch = test_batch['seg_mfcc'].to(device)
                test_data_audio_batch = test_batch['seg_audio'].to(device)
                if a5full:
                    test_data_text_batch = test_batch['seg_text'].to(device).float()
                    test_outputs = model(test_data_spec_batch, test_data_mfcc_batch,
                                         test_data_audio_batch, test_data_text_batch)
                elif multimodal:
                    test_data_text_batch = test_batch['seg_text'].to(device)
                    test_outputs = model(test_data_spec_batch, test_data_mfcc_batch,
                                         test_data_audio_batch, test_data_text_batch)
                else:
                    test_outputs = model(
                        test_data_spec_batch,
                        test_data_mfcc_batch,
                        test_data_audio_batch,
                    )
            test_preds_segs.append(f.log_softmax(test_outputs['M'], dim=1).cpu())
            if branch_preds_segs is not None:
                branch_preds_segs['A'].append(f.log_softmax(test_outputs['A'], dim=1).cpu())
                branch_preds_segs['T'].append(f.log_softmax(test_outputs['T'], dim=1).cpu())

            test_loss = criterion_ce(test_outputs['M'], test_labels_batch)
            total_loss += test_loss.item()

    test_loss = total_loss / len(test_loader)
    test_preds_segs = np.vstack(test_preds_segs)
    test_preds = test_dataset.get_preds(test_preds_segs)

    assert len(test_preds) == test_dataset.n_actual_samples
    test_wa = test_dataset.weighted_accuracy(test_preds)
    test_ua = test_dataset.unweighted_accuracy(test_preds)

    if branch_preds_segs is not None:
        branch_lines = [f"{mode} A5 logits | M WA:{test_wa * 100:.2f} UA:{test_ua * 100:.2f}"]
        for key, label in [('A', 'audio'), ('T', 'text')]:
            branch_preds = np.vstack(branch_preds_segs[key])
            branch_preds = test_dataset.get_preds(branch_preds)
            branch_wa = test_dataset.weighted_accuracy(branch_preds) * 100
            branch_ua = test_dataset.unweighted_accuracy(branch_preds) * 100
            branch_lines.append(f"{label} WA:{branch_wa:.2f} UA:{branch_ua:.2f}")
        print(" | ".join(branch_lines))

    results = (test_loss, test_wa * 100, test_ua * 100)

    if return_matrix:
        test_conf = test_dataset.confusion_matrix_iemocap(test_preds)
        return results, test_conf
    return results


def train(dataset, params, save_label='default'):
    train_dataset = dataset.get_train_dataset()
    train_loader = torch.utils.data.DataLoader(train_dataset,
                                batch_size=params['batch_size'], shuffle=True)
    val_dataset = dataset.get_val_dataset()
    test_dataset = dataset.get_test_dataset()

    print("pytorch version: ", torch.__version__)
    print("cuda version: ", torch.version.cuda)
    if params['use_gpu'] == 1 and torch.cuda.is_available():
        print("gpu name: ", torch.cuda.get_device_name())
    else:
        print("gpu name: CPU")

    device = torch.device("cuda:0") if params['use_gpu'] == 1 and torch.cuda.is_available() else torch.device("cpu")
    text_only = params.get('text_only', False)
    a5full = params.get('use_text_model', False)
    if text_only and a5full:
        raise ValueError("--text_only and --use_text_model are mutually exclusive")
    multimodal = params.get('multimodal', False) and not a5full
    contrastive_weight = params.get('contrastive_weight', 0.1)
    wav2vec2_path = params.get('wav2vec2_path')

    if (a5full or text_only) and params.get('disable_text_if_constant', False):
        if text_features_are_constant(train_dataset.data_text):
            if text_only:
                raise ValueError(
                    "Text-only ablation cannot run because the PKL text features are constant.")
            print("[WARN] Text features are constant on the training split; "
                  "disabling A5 text losses and fusion residual for this fold.")
            params['lambda_clip'] = 0.0
            params['beta_text'] = 0.0
            params['lambda_kl'] = 0.0
            params['fusion_delta_scale'] = 0.0

    if a5full:
        model_kwargs = {
            'temperature': params.get('clip_temperature', 0.07),
            'freeze_wav2vec2': params.get('freeze_wav2vec2', False),
            'softmax_wav_attention': params.get('softmax_wav_attention', False),
            'fusion_delta_scale': params.get('fusion_delta_scale', 1.0),
            'fusion_mode': params.get('fusion_mode', 'uncertainty'),
        }
        if wav2vec2_path:
            model_kwargs['wav2vec2_path'] = wav2vec2_path
        model = Ser_Model_A5Full(**model_kwargs).to(device)
    elif text_only:
        model = Ser_Model_TextOnly().to(device)
    elif multimodal:
        model = Ser_Model_MultiModal(wav2vec2_path=wav2vec2_path).to(device) if wav2vec2_path else Ser_Model_MultiModal().to(device)
    else:
        model = Ser_Model().to(device)

    print(f"Trainable params: {count_parameters(model)}")
    if a5full:
        head_prefixes = (
            'text_encoder',
            'audio_projector',
            'text_projector',
            'audio_gaussian',
            'text_gaussian',
            'text_classifier',
            'fusion_classifier',
        )
        base_params = []
        head_params = []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if name.startswith(head_prefixes):
                head_params.append(param)
            else:
                base_params.append(param)
        head_lr = params['lr'] * params.get('head_lr_multiplier', 10.0)
        optimizer = optim.AdamW([
            {'params': base_params, 'lr': params['lr']},
            {'params': head_params, 'lr': head_lr},
        ])
        print(f"A5 optimizer: base_lr={params['lr']} head_lr={head_lr}")
    elif text_only:
        text_lr = params['lr'] * params.get('head_lr_multiplier', 10.0)
        optimizer = optim.AdamW(model.parameters(), lr=text_lr)
        print(f"Text-only optimizer: lr={text_lr}")
    else:
        optimizer = optim.AdamW(model.parameters(), lr=params['lr'])
    class_weights = make_class_weights(
        train_dataset.seg_label,
        num_classes=train_dataset.num_classes,
        mode=params.get('class_weight_mode', 'none'),
        device=device,
    )
    criterion_train_ce = nn.CrossEntropyLoss(weight=class_weights)
    criterion_eval_ce = nn.CrossEntropyLoss()

    loss_fmt = "{:.04f}"
    acc_fmt2 = "{:.02f}"
    best_val_acc = -1e8
    save_label = save_label or f"ser_val{params['val_id']}_test{params['test_id']}"
    save_path = save_label + '.pth'
    best_epoch = 0
    all_train_loss, all_train_wa, all_train_ua = [], [], []

    for epoch in range(params['num_epochs']):
        total_loss = 0
        total_clip = 0
        total_kl = 0
        total_w_a = 0
        total_w_t = 0
        train_preds = []
        model.train()
        with tqdm(train_loader) as td:
            for train_batch in td:
                optimizer.zero_grad()
                train_labels_batch = train_batch['seg_label'].to(device, dtype=torch.long)

                if text_only:
                    train_data_text_batch = train_batch['seg_text'].to(device).float()
                    outputs = model(train_data_text_batch)
                    train_loss = criterion_train_ce(
                        outputs['M'], train_labels_batch)
                else:
                    train_data_spec_batch = train_batch['seg_spec'].to(device)
                    train_data_mfcc_batch = train_batch['seg_mfcc'].to(device)
                    train_data_audio_batch = train_batch['seg_audio'].to(device)
                    if a5full:
                        train_data_text_batch = train_batch['seg_text'].to(device).float()
                        utt_ids = train_batch.get('seg_utt_id')
                        positive_mask = None
                        if utt_ids is not None:
                            utt_ids = utt_ids.to(device)
                            positive_mask = utt_ids.unsqueeze(0).eq(utt_ids.unsqueeze(1))
                        if params.get('label_aware_contrastive', False):
                            label_mask = train_labels_batch.unsqueeze(0).eq(train_labels_batch.unsqueeze(1))
                            positive_mask = label_mask if positive_mask is None else (positive_mask | label_mask)

                        outputs = model(train_data_spec_batch, train_data_mfcc_batch,
                                        train_data_audio_batch, train_data_text_batch,
                                        return_contrastive=True,
                                        positive_mask=positive_mask)
                        train_loss = (criterion_train_ce(outputs['M'], train_labels_batch) +
                                      params.get('lambda_clip', 0.1) * outputs['contrastive_loss'] +
                                      params.get('beta_audio', 0.2) * criterion_train_ce(outputs['A'], train_labels_batch) +
                                      params.get('beta_text', 0.2) * criterion_train_ce(outputs['T'], train_labels_batch) +
                                      params.get('lambda_kl', 0.0001) * outputs['kl_loss'])
                        total_clip += outputs['contrastive_loss'].item()
                        total_kl += outputs['kl_loss'].item()
                        total_w_a += outputs['weight_a'].mean().item()
                        total_w_t += outputs['weight_t'].mean().item()
                    elif multimodal:
                        train_data_text_batch = train_batch['seg_text'].to(device)
                        outputs = model(train_data_spec_batch, train_data_mfcc_batch,
                                        train_data_audio_batch, train_data_text_batch,
                                        return_contrastive=True)
                        train_loss = criterion_train_ce(outputs['logits'], train_labels_batch) + \
                                    contrastive_weight * outputs['contrastive_loss']
                    else:
                        outputs = model(
                            train_data_spec_batch,
                            train_data_mfcc_batch,
                            train_data_audio_batch,
                        )
                        train_loss = criterion_train_ce(
                            outputs['M'], train_labels_batch)

                train_preds.append(f.log_softmax(outputs['M'], dim=1).cpu().detach().numpy())
                train_loss.backward()
                total_loss += train_loss.item()
                optimizer.step()

        train_preds = np.vstack(train_preds)
        train_preds = train_dataset.get_preds(train_preds)
        train_wa = train_dataset.weighted_accuracy(train_preds) * 100
        train_ua = train_dataset.unweighted_accuracy(train_preds) * 100
        all_train_loss.append(loss_fmt.format(total_loss / len(train_loader)))
        all_train_wa.append(acc_fmt2.format(train_wa))
        all_train_ua.append(acc_fmt2.format(train_ua))

        with torch.no_grad():
            val_result = test('VAL', params, model, criterion_eval_ce, val_dataset,
                              batch_size=64, device=device, multimodal=multimodal,
                              a5full=a5full, text_only=text_only)
            val_loss, val_wa, val_ua = val_result[0], val_result[1], val_result[2]

            if val_wa + val_ua > best_val_acc:
                best_val_acc = val_wa + val_ua
                best_epoch = epoch
                torch.save(model.state_dict(), save_path)

        if a5full:
            print(f"Epoch {epoch+1} | Loss: {total_loss/len(train_loader):.4f} "
                  f"Cont: {total_clip/len(train_loader):.4f} KL: {total_kl/len(train_loader):.4f} "
                  f"W_a: {total_w_a/len(train_loader):.3f} W_t: {total_w_t/len(train_loader):.3f} - "
                  f"Val WA: {val_wa:.2f} UA: {val_ua:.2f} | Best: {best_epoch+1}")
        else:
            print(f"Epoch {epoch+1} | Loss: {total_loss/len(train_loader):.4f} - "
                  f"Val WA: {val_wa:.2f} UA: {val_ua:.2f} | Best: {best_epoch+1}")

        if (epoch + 1) >= params.get('min_epochs', 20) and epoch - best_epoch >= params['early_stop']:
            break

    with torch.no_grad():
        model.load_state_dict(torch.load(save_path, map_location=device))
        test_result, conf = test('TEST', params, model, criterion_eval_ce, test_dataset,
                                  batch_size=64, device=device, return_matrix=True,
                                  multimodal=multimodal, a5full=a5full,
                                  text_only=text_only)
        print("*" * 40)
        print(f"RESULTS: Loss:{test_result[0]:.4f} WA:{test_result[1]:.2f} UA:{test_result[2]:.2f}")
        print(f"Confusion matrix:\n{conf[1]}")

    return (epoch, best_epoch, all_train_loss, all_train_wa, all_train_ua,
            [], [], [],
            loss_fmt.format(test_result[0]),
            acc_fmt2.format(test_result[1]),
            acc_fmt2.format(test_result[2]),
            conf[0])


def seed_everything(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def make_class_weights(labels, num_classes, mode, device):
    if mode == 'none':
        return None

    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=num_classes).astype(np.float32)
    safe_counts = np.maximum(counts, 1.0)
    weights = safe_counts.sum() / (num_classes * safe_counts)
    if mode == 'inverse_sqrt':
        weights = np.sqrt(weights)
    weights = weights / weights.mean()

    print(f"Class counts: {counts.astype(np.int64).tolist()}")
    print(f"CE class weights ({mode}): {[round(float(w), 4) for w in weights]}")
    return torch.tensor(weights, dtype=torch.float32, device=device)


def text_features_are_constant(text_features, atol=1e-6):
    if text_features is None:
        return True
    text_features = np.asarray(text_features)
    if text_features.size == 0:
        return True
    if not np.isfinite(text_features).all():
        return True

    flat = text_features.reshape(text_features.shape[0], -1)
    if flat.shape[0] <= 1:
        return True
    max_delta = np.max(np.abs(flat - flat[0]))
    return max_delta <= atol


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == '__main__':
    main(parse_arguments(sys.argv[1:]))
