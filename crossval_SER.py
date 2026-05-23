import train_ser
from train_ser import parse_arguments
import sys
import pickle
import os
import time


repeat_kfold = 2  # Same as the original CA-MSER GitHub code
localtime = time.localtime(time.time())
str_time = f'{str(localtime.tm_year)}-{str(localtime.tm_mon)}-{str(localtime.tm_mday)}-{str(localtime.tm_hour)}-{str(localtime.tm_min)}'

# ------------ PARAMETERS --------------- #

features_file = '/data/yxf/IEMOCAP/IEMOCAP_multi345200.pkl'

# Original CA-MSER protocol in the released GitHub code: val speaker and test
# speaker are the same. Keep this as the default so A5Full is evaluated on the
# same experimental basis as the original audio-only baseline.
val_id = ['1M', '1F', '2M', '2F', '3M', '3F', '4M', '4F', '5M', '5F']
test_id = ['1M', '1F', '2M', '2F', '3M', '3F', '4M', '4F', '5M', '5F']

# Training params
num_epochs  = '100'
early_stop  = '8'
min_epochs  = '6'
batch_size  = '64'
lr          = '0.00001'
random_seed = 111
gpu = '1'
gpu_ids = ['0']
experiment_mode = 'a5_full'  # audio_only | contrastive_only | a5_full
save_label = f'{str_time}_{experiment_mode}'

# Model params. The three modes share the same pkl path, speaker split,
# optimizer, and original segment-level evaluation protocol.
use_text_model = experiment_mode == 'a5_full'
use_contrastive_only = experiment_mode == 'contrastive_only'
contrastive_weight = '0.1'
wav2vec2_path = '/data/yxf/CA-MSER-BERT/features_extraction/pretrained_model/wav2vec2-base-960h'
text_model_name = '/data/yxf/CA-MSER-BERT/features_extraction/pretrained_model/bert-base-uncased'
text_version = 'clean'
diagnose_a5_branches = True

# A5Full has newly initialized text/alignment/fusion heads, so it needs a
# longer patience than the original audio-only CA-MSER setting.
if use_text_model:
    early_stop = '20'
    min_epochs = '20'

# Loss weights (for new model)
lambda_clip = '0.005'
beta_audio  = '0.2'
beta_text   = '0.05'
beta_seg    = '0.05'
lambda_kl   = '0.000001'
clip_temperature = '0.07'
head_lr_multiplier = '10.0'

# Modality dropout
p_drop_audio = '0.0'
p_drop_text  = '0.0'
freeze_wav2vec2 = False


# Start Cross Validation
all_stat = []

for repeat in range(repeat_kfold):
    seed_val = random_seed + (repeat * 100)
    seed = str(seed_val)

    for v_id, t_id in list(zip(val_id, test_id)):
        fold_save_label = f'{save_label}_rep{repeat}_val{v_id}_test{t_id}'

        argv_list = [
            'train_ser.py',
            features_file,
            '--repeat_idx', str(repeat),
            '--val_id', v_id,
            '--test_id', t_id,
            '--gpu', gpu,
            '--gpu_ids'] + gpu_ids + [
            '--num_epochs', num_epochs,
            '--early_stop', early_stop,
            '--min_epochs', min_epochs,
            '--batch_size', batch_size,
            '--lr', lr,
            '--seed', seed,
            '--save_label', fold_save_label,
            '--pretrained'
        ]

        if use_text_model:
            argv_list.extend([
                '--use_text_model',
                '--text_model_name', text_model_name,
                '--text_version', text_version,
                '--wav2vec2_path', wav2vec2_path,
                '--contrastive_weight', contrastive_weight,
                '--lambda_clip', lambda_clip,
                '--beta_audio', beta_audio,
                '--beta_text', beta_text,
                '--beta_seg', beta_seg,
                '--lambda_kl', lambda_kl,
                '--clip_temperature', clip_temperature,
                '--head_lr_multiplier', head_lr_multiplier,
                '--p_drop_audio', p_drop_audio,
                '--p_drop_text', p_drop_text,
            ])
            if diagnose_a5_branches:
                argv_list.append('--diagnose_a5_branches')
            if freeze_wav2vec2:
                argv_list.append('--freeze_wav2vec2')
        elif use_contrastive_only:
            argv_list.extend([
                '--multimodal',
                '--wav2vec2_path', wav2vec2_path,
                '--contrastive_weight', contrastive_weight,
            ])

        stat = train_ser.main(parse_arguments(argv_list[1:]))
        all_stat.append(stat)
        try:
            os.remove(fold_save_label + '.pth')
        except FileNotFoundError:
            pass

n_total = repeat_kfold * len(val_id)
total_best_epoch, total_epoch, total_loss, total_wa, total_ua = 0, 0, 0, 0, 0

print("\n" + "=" * 60)
print("CROSS-VALIDATION RESULTS")
print("=" * 60)
for i in range(n_total):
    print(f"Fold {i:2d}: BestEpoch={all_stat[i][1]+1:3d} TestLoss={all_stat[i][8]} TestWA={all_stat[i][9]} TestUA={all_stat[i][10]}")
    total_best_epoch += all_stat[i][1]
    total_epoch += all_stat[i][0]
    total_loss += float(all_stat[i][8])
    total_wa += float(all_stat[i][9])
    total_ua += float(all_stat[i][10])

print("-" * 60)
print(f"AVERAGE: BestEpoch={total_best_epoch/n_total + 1:.1f} Loss={total_loss/n_total:.4f} WA={total_wa/n_total:.2f} UA={total_ua/n_total:.2f}")
print("=" * 60)
