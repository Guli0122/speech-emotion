
## 2026-07-19-23-52-28 A1_text_only

settings: `{"base_seed": 111, "batch_size": 64, "beta_audio": 0.2, "beta_text": 0.02, "class_weight_mode": "none", "features_file": "/data/yxf/IEMOCAP/IEMOCAP_multi345_regen200.pkl", "fusion_delta_scale": 0.2, "fusion_mode": "none", "label_aware_contrastive": false, "lambda_clip": 0.0, "lambda_kl": 0.0, "lr": 1e-05, "model": "text", "num_epochs": 100, "protocol": "legacy_same_speaker_val_test", "repeat_kfold": 2, "softmax_wav_attention": false, "speakers": ["1M", "1F", "2M", "2F", "3M", "3F", "4M", "4F", "5M", "5F"]}`

Fold  0: BestEpoch= 53 TestLoss=1.4454 TestWA=67.32 TestUA=69.61
Fold  1: BestEpoch= 15 TestLoss=1.4182 TestWA=63.64 TestUA=64.26
Fold  2: BestEpoch= 21 TestLoss=1.2356 TestWA=68.08 TestUA=69.02
Fold  3: BestEpoch= 15 TestLoss=0.9774 TestWA=72.35 TestUA=73.89
Fold  4: BestEpoch=  9 TestLoss=1.0160 TestWA=65.98 TestUA=66.52
Fold  5: BestEpoch= 16 TestLoss=1.0688 TestWA=66.67 TestUA=67.94
Fold  6: BestEpoch=  5 TestLoss=0.8516 TestWA=63.82 TestUA=64.82
Fold  7: BestEpoch= 24 TestLoss=1.0967 TestWA=68.94 TestUA=68.81
Fold  8: BestEpoch=  6 TestLoss=0.7077 TestWA=68.05 TestUA=67.52
Fold  9: BestEpoch= 27 TestLoss=1.4409 TestWA=60.85 TestUA=61.14
Fold 10: BestEpoch= 34 TestLoss=1.4592 TestWA=68.40 TestUA=71.73
Fold 11: BestEpoch= 25 TestLoss=1.4696 TestWA=64.02 TestUA=65.18
Fold 12: BestEpoch= 16 TestLoss=1.0536 TestWA=69.00 TestUA=71.81
Fold 13: BestEpoch= 10 TestLoss=0.9151 TestWA=71.31 TestUA=72.10
Fold 14: BestEpoch= 16 TestLoss=1.1403 TestWA=66.93 TestUA=66.65
Fold 15: BestEpoch= 51 TestLoss=1.5429 TestWA=65.90 TestUA=66.72
Fold 16: BestEpoch= 30 TestLoss=1.6428 TestWA=65.61 TestUA=66.57
Fold 17: BestEpoch= 20 TestLoss=1.0633 TestWA=69.51 TestUA=69.89
Fold 18: BestEpoch= 24 TestLoss=1.2710 TestWA=68.20 TestUA=69.92
Fold 19: BestEpoch= 29 TestLoss=1.3498 TestWA=65.42 TestUA=65.05
ABLATION AVERAGE A1: BestEpoch=22.3 Loss=1.2083 WA=67.00 UA=67.96

## 2026-07-19-23-52-28 A2_residual_fusion

settings: `{"base_seed": 111, "batch_size": 64, "beta_audio": 0.2, "beta_text": 0.02, "class_weight_mode": "none", "features_file": "/data/yxf/IEMOCAP/IEMOCAP_multi345_regen200.pkl", "fusion_delta_scale": 0.2, "fusion_mode": "deterministic", "label_aware_contrastive": false, "lambda_clip": 0.0, "lambda_kl": 0.0, "lr": 1e-05, "model": "a5", "num_epochs": 100, "protocol": "legacy_same_speaker_val_test", "repeat_kfold": 2, "softmax_wav_attention": false, "speakers": ["1M", "1F", "2M", "2F", "3M", "3F", "4M", "4F", "5M", "5F"]}`

Fold  0: BestEpoch= 33 TestLoss=0.8880 TestWA=75.40 TestUA=78.94
Fold  1: BestEpoch=  9 TestLoss=0.7563 TestWA=70.64 TestUA=74.10
Fold  2: BestEpoch= 27 TestLoss=0.8424 TestWA=76.94 TestUA=81.21
Fold  3: BestEpoch= 67 TestLoss=0.9746 TestWA=82.33 TestUA=82.47
Fold  4: BestEpoch= 29 TestLoss=0.8380 TestWA=73.93 TestUA=74.14
Fold  5: BestEpoch= 68 TestLoss=1.3496 TestWA=75.10 TestUA=74.12
Fold  6: BestEpoch= 39 TestLoss=1.1154 TestWA=73.36 TestUA=76.61
Fold  7: BestEpoch= 58 TestLoss=0.9384 TestWA=78.22 TestUA=76.96
Fold  8: BestEpoch= 31 TestLoss=0.7393 TestWA=78.03 TestUA=79.82
Fold  9: BestEpoch= 18 TestLoss=0.7279 TestWA=73.39 TestUA=75.46
Fold 10: BestEpoch= 45 TestLoss=1.1092 TestWA=76.84 TestUA=78.03
Fold 11: BestEpoch= 27 TestLoss=1.1370 TestWA=71.21 TestUA=73.90
Fold 12: BestEpoch= 44 TestLoss=1.0859 TestWA=76.94 TestUA=81.21
Fold 13: BestEpoch= 45 TestLoss=0.8790 TestWA=81.91 TestUA=81.37
Fold 14: BestEpoch= 34 TestLoss=0.9164 TestWA=75.83 TestUA=75.95
Fold 15: BestEpoch= 67 TestLoss=1.4033 TestWA=74.33 TestUA=73.91
Fold 16: BestEpoch= 16 TestLoss=0.8259 TestWA=73.96 TestUA=75.22
Fold 17: BestEpoch= 26 TestLoss=0.6524 TestWA=80.30 TestUA=77.71
Fold 18: BestEpoch= 25 TestLoss=0.6409 TestWA=77.73 TestUA=80.05
Fold 19: BestEpoch= 12 TestLoss=0.7042 TestWA=73.56 TestUA=76.54
ABLATION AVERAGE A2: BestEpoch=36.0 Loss=0.9262 WA=76.00 UA=77.39

## 2026-07-19-23-52-28 A3_residual_fusion_clip

settings: `{"base_seed": 111, "batch_size": 64, "beta_audio": 0.2, "beta_text": 0.02, "class_weight_mode": "none", "features_file": "/data/yxf/IEMOCAP/IEMOCAP_multi345_regen200.pkl", "fusion_delta_scale": 0.2, "fusion_mode": "deterministic", "label_aware_contrastive": false, "lambda_clip": 0.001, "lambda_kl": 0.0, "lr": 1e-05, "model": "a5", "num_epochs": 100, "protocol": "legacy_same_speaker_val_test", "repeat_kfold": 2, "softmax_wav_attention": false, "speakers": ["1M", "1F", "2M", "2F", "3M", "3F", "4M", "4F", "5M", "5F"]}`

Fold  0: BestEpoch= 24 TestLoss=0.7425 TestWA=77.20 TestUA=79.88
Fold  1: BestEpoch=  9 TestLoss=0.7663 TestWA=68.94 TestUA=72.23
Fold  2: BestEpoch= 57 TestLoss=1.2761 TestWA=77.68 TestUA=81.53
Fold  3: BestEpoch= 69 TestLoss=1.0920 TestWA=82.33 TestUA=82.75
Fold  4: BestEpoch= 75 TestLoss=1.3850 TestWA=76.47 TestUA=76.96
Fold  5: BestEpoch= 17 TestLoss=0.8915 TestWA=70.69 TestUA=70.42
Fold  6: BestEpoch= 43 TestLoss=1.1495 TestWA=75.35 TestUA=77.68
Fold  7: BestEpoch= 21 TestLoss=0.5695 TestWA=76.14 TestUA=74.42
Fold  8: BestEpoch= 21 TestLoss=0.7248 TestWA=76.96 TestUA=78.67
Fold  9: BestEpoch= 52 TestLoss=1.1053 TestWA=75.93 TestUA=77.82
Fold 10: BestEpoch= 47 TestLoss=1.1215 TestWA=76.66 TestUA=79.43
Fold 11: BestEpoch= 23 TestLoss=0.9682 TestWA=70.64 TestUA=72.83
Fold 12: BestEpoch= 55 TestLoss=1.2034 TestWA=77.49 TestUA=80.38
Fold 13: BestEpoch= 66 TestLoss=0.9799 TestWA=82.74 TestUA=82.36
Fold 14: BestEpoch= 61 TestLoss=1.1525 TestWA=75.83 TestUA=75.64
Fold 15: BestEpoch= 25 TestLoss=0.9340 TestWA=74.71 TestUA=73.69
Fold 16: BestEpoch= 27 TestLoss=0.8865 TestWA=74.55 TestUA=75.81
Fold 17: BestEpoch= 33 TestLoss=0.7700 TestWA=78.41 TestUA=77.27
Fold 18: BestEpoch= 28 TestLoss=0.6797 TestWA=78.80 TestUA=78.58
Fold 19: BestEpoch= 20 TestLoss=0.7903 TestWA=74.07 TestUA=75.69
ABLATION AVERAGE A3: BestEpoch=38.6 Loss=0.9594 WA=76.08 UA=77.20

## 2026-07-19-23-52-28 A4_residual_uncertainty

settings: `{"base_seed": 111, "batch_size": 64, "beta_audio": 0.2, "beta_text": 0.02, "class_weight_mode": "none", "features_file": "/data/yxf/IEMOCAP/IEMOCAP_multi345_regen200.pkl", "fusion_delta_scale": 0.2, "fusion_mode": "uncertainty", "label_aware_contrastive": false, "lambda_clip": 0.0, "lambda_kl": 1e-06, "lr": 1e-05, "model": "a5", "num_epochs": 100, "protocol": "legacy_same_speaker_val_test", "repeat_kfold": 2, "softmax_wav_attention": false, "speakers": ["1M", "1F", "2M", "2F", "3M", "3F", "4M", "4F", "5M", "5F"]}`

Fold  0: BestEpoch= 14 TestLoss=0.7273 TestWA=75.22 TestUA=78.71
Fold  1: BestEpoch= 18 TestLoss=0.9504 TestWA=71.59 TestUA=73.49
Fold  2: BestEpoch= 16 TestLoss=0.7560 TestWA=77.31 TestUA=80.28
Fold  3: BestEpoch= 28 TestLoss=0.8233 TestWA=80.67 TestUA=81.12
Fold  4: BestEpoch= 60 TestLoss=1.4779 TestWA=76.63 TestUA=76.80
Fold  5: BestEpoch= 49 TestLoss=1.4106 TestWA=75.29 TestUA=75.51
Fold  6: BestEpoch= 17 TestLoss=0.9998 TestWA=74.75 TestUA=76.89
Fold  7: BestEpoch= 46 TestLoss=0.8147 TestWA=81.63 TestUA=80.23
Fold  8: BestEpoch=  8 TestLoss=0.6305 TestWA=76.04 TestUA=77.58
Fold  9: BestEpoch= 18 TestLoss=0.9218 TestWA=74.41 TestUA=74.26
Fold 10: BestEpoch= 27 TestLoss=0.8636 TestWA=77.38 TestUA=79.35
Fold 11: BestEpoch= 98 TestLoss=2.2876 TestWA=72.73 TestUA=75.96
Fold 12: BestEpoch= 19 TestLoss=0.9287 TestWA=75.83 TestUA=80.10
Fold 13: BestEpoch= 50 TestLoss=0.9395 TestWA=83.16 TestUA=83.74
Fold 14: BestEpoch= 50 TestLoss=1.2605 TestWA=74.88 TestUA=75.24
Fold 15: BestEpoch= 18 TestLoss=0.8871 TestWA=73.37 TestUA=73.07
Fold 16: BestEpoch= 45 TestLoss=1.5885 TestWA=74.95 TestUA=77.96
Fold 17: BestEpoch= 73 TestLoss=0.9411 TestWA=82.58 TestUA=80.27
Fold 18: BestEpoch= 17 TestLoss=0.7500 TestWA=75.58 TestUA=77.34
Fold 19: BestEpoch= 28 TestLoss=1.0289 TestWA=74.24 TestUA=75.13
ABLATION AVERAGE A4: BestEpoch=35.0 Loss=1.0494 WA=76.41 UA=77.65

## 2026-07-19-23-52-28 A5_full

settings: `{"base_seed": 111, "batch_size": 64, "beta_audio": 0.2, "beta_text": 0.02, "class_weight_mode": "none", "features_file": "/data/yxf/IEMOCAP/IEMOCAP_multi345_regen200.pkl", "fusion_delta_scale": 0.2, "fusion_mode": "uncertainty", "label_aware_contrastive": false, "lambda_clip": 0.001, "lambda_kl": 1e-06, "lr": 1e-05, "model": "a5", "num_epochs": 100, "protocol": "legacy_same_speaker_val_test", "repeat_kfold": 2, "softmax_wav_attention": false, "speakers": ["1M", "1F", "2M", "2F", "3M", "3F", "4M", "4F", "5M", "5F"]}`

Fold  0: BestEpoch= 35 TestLoss=1.0234 TestWA=75.94 TestUA=79.08
Fold  1: BestEpoch= 32 TestLoss=1.2686 TestWA=71.97 TestUA=72.80
Fold  2: BestEpoch= 22 TestLoss=0.9602 TestWA=76.01 TestUA=80.14
Fold  3: BestEpoch= 19 TestLoss=0.6760 TestWA=80.46 TestUA=81.72
Fold  4: BestEpoch= 64 TestLoss=1.4549 TestWA=76.47 TestUA=77.17
Fold  5: BestEpoch= 66 TestLoss=1.5482 TestWA=75.29 TestUA=75.36
Fold  6: BestEpoch= 17 TestLoss=1.0385 TestWA=73.76 TestUA=76.58
Fold  7: BestEpoch= 44 TestLoss=0.6431 TestWA=82.58 TestUA=81.31
Fold  8: BestEpoch= 15 TestLoss=0.7171 TestWA=76.19 TestUA=77.25
Fold  9: BestEpoch= 65 TestLoss=1.4223 TestWA=76.95 TestUA=77.20
Fold 10: BestEpoch= 15 TestLoss=0.7134 TestWA=76.12 TestUA=78.29
Fold 11: BestEpoch= 25 TestLoss=1.2445 TestWA=71.59 TestUA=71.86
Fold 12: BestEpoch= 24 TestLoss=1.0927 TestWA=75.46 TestUA=80.75
Fold 13: BestEpoch= 63 TestLoss=0.9429 TestWA=82.95 TestUA=83.54
Fold 14: BestEpoch= 58 TestLoss=1.4080 TestWA=74.72 TestUA=75.00
Fold 15: BestEpoch= 47 TestLoss=1.2925 TestWA=72.99 TestUA=72.95
Fold 16: BestEpoch=  5 TestLoss=0.7355 TestWA=73.56 TestUA=75.37
Fold 17: BestEpoch= 83 TestLoss=0.9829 TestWA=82.95 TestUA=81.61
Fold 18: BestEpoch= 44 TestLoss=1.0315 TestWA=76.96 TestUA=77.00
Fold 19: BestEpoch= 73 TestLoss=1.5249 TestWA=76.44 TestUA=77.62
ABLATION AVERAGE A5: BestEpoch=40.8 Loss=1.0861 WA=76.47 UA=77.63

## 2026-07-19-23-52-28 ABLATION_RUN_SUMMARY

ABLATION RUN SUMMARY
Run ID: 2026-07-19-23-52-28

| Group | Configuration | Folds | BestEpoch | Loss | WA | UA |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A1 | text_only | 20 | 22.3 | 1.2083 | 67.00 | 67.96 |
| A2 | residual_fusion | 20 | 36.0 | 0.9262 | 76.00 | 77.39 |
| A3 | residual_fusion_clip | 20 | 38.6 | 0.9594 | 76.08 | 77.20 |
| A4 | residual_uncertainty | 20 | 35.0 | 1.0494 | 76.41 | 77.65 |
| A5 | full | 20 | 40.8 | 1.0861 | 76.47 | 77.63 |

ABLATION RUN COMPLETE: 2026-07-19-23-52-28 (A1, A2, A3, A4, A5)
