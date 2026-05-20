import sys
import argparse
import pickle
from data_utils import SERDataset, TextAudioUtteranceDataset, text_audio_collate_fn
from data_utils import TrainDataset, TestDataset
import torch
import numpy as np
from models.ser_model import Ser_Model, Ser_Model_MultiModal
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
        'text_model_name': args.text_model_name,
        'text_version': args.text_version,
        'lambda_clip': args.lambda_clip,
        'beta_audio': args.beta_audio,
        'beta_text': args.beta_text,
        'beta_seg': args.beta_seg,
        'lambda_kl': args.lambda_kl,
        'p_drop_audio': args.p_drop_audio,
        'p_drop_text': args.p_drop_text,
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

    if params['use_text_model']:
        train_stat = train_tau_ca_mser(features_data, params, save_label=args.save_label)
    else:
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
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.0001)
    parser.add_argument('--seed', type=int, default=100)
    parser.add_argument('--gpu', type=int, default=1)
    parser.add_argument('--gpu_ids', type=list, default=[0])
    parser.add_argument('--save_label', type=str, default=None)
    parser.add_argument('--oversampling', action='store_true')
    parser.add_argument('--pretrained', action='store_true')
    parser.add_argument('--multimodal', action='store_true')
    parser.add_argument('--contrastive_weight', type=float, default=0.1)
    parser.add_argument('--wav2vec2_path', type=str, default=None)

    # TAU-CA-MSER parameters
    parser.add_argument('--use_text_model', action='store_true',
        help='Use TAU-CA-MSER utterance-level multimodal model')
    parser.add_argument('--text_model_name', type=str,
        default='/data/yxf/CA-MSER-BERT/features_extraction/pretrained_model/bert-base-uncased')
    parser.add_argument('--text_version', type=str, default='clean')
    parser.add_argument('--lambda_clip', type=float, default=0.1)
    parser.add_argument('--beta_audio', type=float, default=0.2)
    parser.add_argument('--beta_text', type=float, default=0.2)
    parser.add_argument('--beta_seg', type=float, default=0.1)
    parser.add_argument('--lambda_kl', type=float, default=0.0001)
    parser.add_argument('--p_drop_audio', type=float, default=0.1)
    parser.add_argument('--p_drop_text', type=float, default=0.1)

    return parser.parse_args(argv)


# =============================================================================
# TAU-CA-MSER Training
# =============================================================================

def _build_utterance_dataset(features_data, speaker_ids):
    """Build TextAudioUtteranceDataset from a list of speaker IDs."""
    from sklearn import preprocessing
    from collections import defaultdict

    all_data = defaultdict(list)
    for spk in speaker_ids:
        data = features_data[spk]
        for key in ['seg_spec', 'seg_mfcc', 'seg_audio', 'seg_label', 'utter_label', 'seg_num']:
            all_data[key].append(data[key])

        if 'text_features' in data:
            all_data['text_features'].append(data['text_features'])
        if 'utt_text' in data:
            all_data.setdefault('utt_text', [])
            all_data['utt_text'].extend(data.get('utt_text', []))

    # Concatenate
    merged = {}
    for key in all_data:
        if key == 'utt_text':
            merged[key] = all_data[key]
        else:
            merged[key] = np.concatenate(all_data[key], axis=0)

    # --- Normalize spectrogram (MinMax to [0,1]) ---
    nch = merged['seg_spec'].shape[1]
    nfreq = merged['seg_spec'].shape[2]
    ntime = merged['seg_spec'].shape[3]
    spec_data = merged['seg_spec']

    rearrange = lambda x: x.transpose(1, 0, 3, 2).reshape(nch, -1, nfreq)
    spec_data = rearrange(spec_data)

    scaler = preprocessing.MinMaxScaler(feature_range=(0, 1))
    for ch in range(nch):
        scaler.fit(spec_data[ch])
        spec_data[ch] = scaler.transform(spec_data[ch])

    rearrange = lambda x: x.reshape(nch, -1, ntime, nfreq).transpose(1, 0, 3, 2)
    spec_data = rearrange(spec_data)

    # --- Convert 1-channel to 3-channel grayscale with AlexNet preprocessing ---
    # Replicates SERDataset._spec_to_gray logic in numpy/torch
    spec_data = np.clip(spec_data, 0.0, 1.0).astype(np.float32)
    N = spec_data.shape[0]
    F = spec_data.shape[2]
    T_ = spec_data.shape[3]

    # Pre-allocate: [N, 3, 256, 256] after resize
    # We'll resize on-the-fly in forward to save memory, just duplicate channels here
    # Actually: AlexNet expects [3, 256, 384], so just do channel repeat and let
    # torchvision's Resize handle spatial transform in forward.

    # Repeat 1 channel -> 3 channels (gray image)
    spec_data = np.repeat(spec_data, 3, axis=1)  # [N, 3, F, T]
    # Flip frequency axis (original code does this)
    spec_data = np.flip(spec_data, axis=2)

    merged['seg_spec'] = spec_data.astype(np.float32)

    return TextAudioUtteranceDataset(merged, max_seg_per_utt=8)


def train_tau_ca_mser(features_data, params, save_label='default'):
    """Train TAU-CA-MSER: utterance-level multimodal model."""

    val_id = params['val_id']
    test_id = params['test_id']
    all_speakers = list(features_data.keys())

    train_speakers = [s for s in all_speakers if s not in [val_id, test_id]]
    print(f"Train speakers: {train_speakers}")
    print(f"Val speaker:   {val_id}")
    print(f"Test speaker:  {test_id}")

    # Build datasets
    train_dataset = _build_utterance_dataset(features_data, train_speakers)
    val_dataset = _build_utterance_dataset(features_data, [val_id])
    test_dataset = _build_utterance_dataset(features_data, [test_id])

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
    device = torch.device("cuda:0") if params['use_gpu'] == 1 else torch.device("cpu")
    print(f"Using device: {device}")

    # Model
    model = TextAudioSERModel(
        num_classes=4,
        wav2vec2_path=params.get('wav2vec2_path'),
    ).to(device)
    print(f"Trainable params: {count_parameters(model)}")

    # Weights
    lambda_clip = params.get('lambda_clip', 0.1)
    beta_audio = params.get('beta_audio', 0.2)
    beta_text = params.get('beta_text', 0.2)
    beta_seg = params.get('beta_seg', 0.1)
    p_drop_audio = params.get('p_drop_audio', 0.0)
    p_drop_text = params.get('p_drop_text', 0.0)

    # Optimizer
    optimizer = optim.AdamW(model.parameters(), lr=params['lr'])
    criterion_ce = nn.CrossEntropyLoss()

    loss_fmt = "{:.04f}"
    acc_fmt = "{:.02f}"
    best_val_acc = -1e8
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
        all_preds = []
        all_labels = []

        with tqdm(train_loader) as td:
            for batch in td:
                optimizer.zero_grad()

                seg_spec = batch['seg_spec'].to(device)
                seg_mfcc = batch['seg_mfcc'].to(device)
                seg_audio = batch['seg_audio'].to(device)
                seg_mask = batch['seg_mask'].to(device)
                text_feat = batch['text_features'].to(device)
                labels = batch['label'].to(device)

                # Modality dropout
                drop_a = random.random() < p_drop_audio
                drop_t = random.random() < p_drop_text

                outputs = model(seg_spec, seg_mfcc, seg_audio, seg_mask, text_feat,
                                return_clip=True, drop_audio=drop_a, drop_text=drop_t)

                B, K_max = seg_mask.shape

                # Segment loss (per-segment CE, only valid positions)
                seg_logits = outputs['S']  # [B, K_max, 4]
                labels_expanded = labels.unsqueeze(1).expand(-1, K_max)  # [B, K_max]
                seg_loss = criterion_ce(seg_logits.reshape(-1, 4), labels_expanded.reshape(-1))
                # Weight by valid mask
                valid_count = seg_mask.sum()
                if valid_count > 0:
                    seg_loss = (criterion_ce(seg_logits[seg_mask.bool()],
                                labels_expanded[seg_mask.bool()]) if valid_count > 1
                                else torch.tensor(0.0, device=device))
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
                           beta_seg * seg_loss + l_kl)

                l_total.backward()
                optimizer.step()

                total_loss += l_total.item()
                total_l_f += l_f.item()
                total_l_clip += l_clip.item()

                # Track predictions
                preds = outputs['M'].argmax(dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(labels.cpu().numpy())

                td.set_postfix(loss=f"{l_total.item():.4f}", clip=f"{l_clip.item():.3f}")

        # Validation
        with torch.no_grad():
            model.eval()
            val_preds = []
            val_labels_list = []
            for batch in val_loader:
                outputs = model(batch['seg_spec'].to(device),
                                batch['seg_mfcc'].to(device),
                                batch['seg_audio'].to(device),
                                batch['seg_mask'].to(device),
                                batch['text_features'].to(device))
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
              f"Val WA: {val_wa:.2f} UA: {val_ua:.2f} | Best: {best_epoch+1}")

        if epoch - best_epoch >= params['early_stop'] and epoch > 5:
            break

    # Test
    with torch.no_grad():
        model.load_state_dict(torch.load(save_path))
        model.eval()
        test_preds, test_labels = [], []
        for batch in test_loader:
            outputs = model(batch['seg_spec'].to(device),
                            batch['seg_mfcc'].to(device),
                            batch['seg_audio'].to(device),
                            batch['seg_mask'].to(device),
                            batch['text_features'].to(device))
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
        print(f"RESULTS ON TEST SET: WA: {test_wa:.2f}  UA: {test_ua:.2f}")

    return (epoch, best_epoch, [], [], [], [], [], [],
            f"{0:.4f}", f"{test_wa:.2f}", f"{test_ua:.2f}", None)


# =============================================================================
# Original Training (Audio-only or old Multimodal) -- kept for backward compat
# =============================================================================

def test(mode, params, model, criterion_ce, test_dataset, batch_size, device,
         return_matrix=False, multimodal=False):
    total_loss = 0
    test_preds_segs = []
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False)

    model.eval()

    with tqdm(test_loader) as td:
        for test_batch in td:
            test_data_spec_batch = test_batch['seg_spec'].to(device)
            test_data_mfcc_batch = test_batch['seg_mfcc'].to(device)
            test_data_audio_batch = test_batch['seg_audio'].to(device)
            test_labels_batch = test_batch['seg_label'].to(device, dtype=torch.long)

            if multimodal:
                test_data_text_batch = test_batch['seg_text'].to(device)
                test_outputs = model(test_data_spec_batch, test_data_mfcc_batch,
                                     test_data_audio_batch, test_data_text_batch)
            else:
                test_outputs = model(test_data_spec_batch, test_data_mfcc_batch, test_data_audio_batch)
            test_preds_segs.append(f.log_softmax(test_outputs['M'], dim=1).cpu())

            test_loss = criterion_ce(test_outputs['M'], test_labels_batch)
            total_loss += test_loss.item()

    test_loss = total_loss / len(test_loader)
    test_preds_segs = np.vstack(test_preds_segs)
    test_preds = test_dataset.get_preds(test_preds_segs)

    assert len(test_preds) == test_dataset.n_actual_samples
    test_wa = test_dataset.weighted_accuracy(test_preds)
    test_ua = test_dataset.unweighted_accuracy(test_preds)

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
    print("gpu name: ", torch.cuda.get_device_name())

    device = torch.device("cuda:0") if params['use_gpu'] == 1 else torch.device("cpu")
    multimodal = params.get('multimodal', False)
    contrastive_weight = params.get('contrastive_weight', 0.1)
    wav2vec2_path = params.get('wav2vec2_path')

    if multimodal:
        model = Ser_Model_MultiModal(wav2vec2_path=wav2vec2_path).to(device) if wav2vec2_path else Ser_Model_MultiModal().to(device)
    else:
        model = Ser_Model().to(device)

    print(f"Trainable params: {count_parameters(model)}")
    optimizer = optim.AdamW(model.parameters(), lr=params['lr'])
    criterion_ce = nn.CrossEntropyLoss()

    loss_fmt = "{:.04f}"
    acc_fmt2 = "{:.02f}"
    best_val_acc = -1e8
    save_path = save_label + '.pth'
    best_epoch = 0
    all_train_loss, all_train_wa, all_train_ua = [], [], []

    for epoch in range(params['num_epochs']):
        total_loss = 0
        train_preds = []
        model.train()
        with tqdm(train_loader) as td:
            for train_batch in td:
                optimizer.zero_grad()
                train_data_spec_batch = train_batch['seg_spec'].to(device)
                train_data_mfcc_batch = train_batch['seg_mfcc'].to(device)
                train_data_audio_batch = train_batch['seg_audio'].to(device)
                train_labels_batch = train_batch['seg_label'].to(device, dtype=torch.long)

                if multimodal:
                    train_data_text_batch = train_batch['seg_text'].to(device)
                    outputs = model(train_data_spec_batch, train_data_mfcc_batch,
                                    train_data_audio_batch, train_data_text_batch,
                                    return_contrastive=True)
                    train_loss = criterion_ce(outputs['logits'], train_labels_batch) + \
                                contrastive_weight * outputs['contrastive_loss']
                else:
                    outputs = model(train_data_spec_batch, train_data_mfcc_batch, train_data_audio_batch)
                    train_loss = criterion_ce(outputs['M'], train_labels_batch)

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
            val_result = test('VAL', params, model, criterion_ce, val_dataset,
                              batch_size=64, device=device, multimodal=multimodal)
            val_loss, val_wa, val_ua = val_result[0], val_result[1], val_result[2]

            if val_wa + val_ua > best_val_acc:
                best_val_acc = val_wa + val_ua
                best_epoch = epoch
                torch.save(model.state_dict(), save_path)

        print(f"Epoch {epoch+1} | Loss: {total_loss/len(train_loader):.4f} - "
              f"Val WA: {val_wa:.2f} UA: {val_ua:.2f} | Best: {best_epoch+1}")

        if epoch - best_epoch >= params['early_stop'] and epoch > 5:
            break

    with torch.no_grad():
        model.load_state_dict(torch.load(save_path))
        test_result, conf = test('TEST', params, model, criterion_ce, test_dataset,
                                  batch_size=64, device=device, return_matrix=True,
                                  multimodal=multimodal)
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
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == '__main__':
    main(parse_arguments(sys.argv[1:]))
