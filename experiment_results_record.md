## 2026-07-08 CA-MSER cross-validation result

AVERAGE: BestEpoch=37.2 Loss=1.3510 WA=71.87 UA=73.24

## 2026-7-9-1-15 a5_full

settings: class_weight_mode=inverse_sqrt, label_aware_contrastive=True, softmax_wav_attention=True

Fold  0: BestEpoch= 55 TestLoss=1.7837 TestWA=70.38 TestUA=70.64
Fold  1: BestEpoch= 19 TestLoss=1.0120 TestWA=67.80 TestUA=69.06
Fold  2: BestEpoch= 62 TestLoss=1.8504 TestWA=72.51 TestUA=76.70
Fold  3: BestEpoch= 21 TestLoss=0.9436 TestWA=71.73 TestUA=71.36
Fold  4: BestEpoch= 40 TestLoss=1.5819 TestWA=64.71 TestUA=65.64
Fold  5: BestEpoch= 14 TestLoss=1.0197 TestWA=63.22 TestUA=62.27
Fold  6: BestEpoch= 33 TestLoss=1.4368 TestWA=68.79 TestUA=67.87
Fold  7: BestEpoch= 21 TestLoss=0.9754 TestWA=60.98 TestUA=59.51
Fold  8: BestEpoch= 25 TestLoss=1.1965 TestWA=66.51 TestUA=64.48
Fold  9: BestEpoch= 25 TestLoss=1.0146 TestWA=68.14 TestUA=69.79
Fold 10: BestEpoch= 73 TestLoss=2.0303 TestWA=69.66 TestUA=72.63
Fold 11: BestEpoch= 32 TestLoss=1.3446 TestWA=67.42 TestUA=68.93
Fold 12: BestEpoch= 34 TestLoss=1.2295 TestWA=69.19 TestUA=74.53
Fold 13: BestEpoch= 42 TestLoss=1.3575 TestWA=70.48 TestUA=69.87
Fold 14: BestEpoch= 81 TestLoss=2.4618 TestWA=65.50 TestUA=66.00
Fold 15: BestEpoch= 36 TestLoss=1.6917 TestWA=63.41 TestUA=62.71
Fold 16: BestEpoch= 29 TestLoss=1.2898 TestWA=68.79 TestUA=70.06
Fold 17: BestEpoch= 23 TestLoss=1.0165 TestWA=61.74 TestUA=59.73
Fold 18: BestEpoch= 28 TestLoss=1.3268 TestWA=64.98 TestUA=65.03
Fold 19: BestEpoch= 41 TestLoss=1.3806 TestWA=66.44 TestUA=69.33
AVERAGE: BestEpoch=36.7 Loss=1.3972 WA=67.12 UA=67.81

## 2026-7-9-23-25 a5_full

settings: class_weight_mode=none, label_aware_contrastive=False, softmax_wav_attention=False, fusion_delta_scale=1.0, disable_text_if_constant=True

Fold  0: BestEpoch= 38 TestLoss=1.3038 TestWA=73.43 TestUA=74.49
Fold  1: BestEpoch= 10 TestLoss=0.9520 TestWA=67.80 TestUA=72.08
Fold  2: BestEpoch= 19 TestLoss=0.9092 TestWA=74.91 TestUA=78.77
Fold  3: BestEpoch= 44 TestLoss=1.1918 TestWA=79.42 TestUA=79.97
Fold  4: BestEpoch= 51 TestLoss=1.3584 TestWA=70.11 TestUA=70.89
Fold  5: BestEpoch= 17 TestLoss=1.0368 TestWA=69.16 TestUA=69.05
Fold  6: BestEpoch= 49 TestLoss=1.8600 TestWA=67.99 TestUA=70.24
Fold  7: BestEpoch= 54 TestLoss=1.3690 TestWA=74.43 TestUA=72.36
Fold  8: BestEpoch= 28 TestLoss=1.2982 TestWA=71.89 TestUA=73.41
Fold  9: BestEpoch= 51 TestLoss=1.3453 TestWA=74.75 TestUA=76.54
Fold 10: BestEpoch= 29 TestLoss=1.0637 TestWA=70.92 TestUA=72.41
Fold 11: BestEpoch= 13 TestLoss=0.9488 TestWA=67.61 TestUA=70.53
Fold 12: BestEpoch= 17 TestLoss=0.9009 TestWA=74.17 TestUA=77.90
Fold 13: BestEpoch= 22 TestLoss=0.8524 TestWA=74.84 TestUA=75.11
Fold 14: BestEpoch= 48 TestLoss=1.3482 TestWA=71.38 TestUA=71.68
Fold 15: BestEpoch= 56 TestLoss=1.7848 TestWA=69.16 TestUA=69.90
Fold 16: BestEpoch= 26 TestLoss=1.3466 TestWA=69.38 TestUA=71.49
Fold 17: BestEpoch= 45 TestLoss=1.2962 TestWA=76.33 TestUA=73.56
Fold 18: BestEpoch= 71 TestLoss=1.8432 TestWA=73.12 TestUA=74.81
Fold 19: BestEpoch= 64 TestLoss=1.5996 TestWA=73.56 TestUA=74.36
AVERAGE: BestEpoch=37.6 Loss=1.2804 WA=72.22 UA=73.48

## 2026-7-15-0-21 a5_full

settings: features_file=/data/yxf/IEMOCAP/IEMOCAP_multi345_regen200.pkl, lambda_clip=0.001, beta_text=0.02, class_weight_mode=none, label_aware_contrastive=False, softmax_wav_attention=False, fusion_delta_scale=0.2, disable_text_if_constant=True

Fold  0: BestEpoch= 12 TestLoss=0.6192 TestWA=76.84 TestUA=79.30
Fold  1: BestEpoch= 14 TestLoss=0.8629 TestWA=72.73 TestUA=74.48
Fold  2: BestEpoch= 47 TestLoss=1.4567 TestWA=77.12 TestUA=80.59
Fold  3: BestEpoch= 49 TestLoss=0.8341 TestWA=83.78 TestUA=84.49
Fold  4: BestEpoch= 31 TestLoss=1.0393 TestWA=75.20 TestUA=75.13
Fold  5: BestEpoch= 59 TestLoss=1.4176 TestWA=74.52 TestUA=74.18
Fold  6: BestEpoch= 17 TestLoss=1.0180 TestWA=74.75 TestUA=77.32
Fold  7: BestEpoch= 17 TestLoss=0.5417 TestWA=80.49 TestUA=77.20
Fold  8: BestEpoch= 55 TestLoss=1.0704 TestWA=78.34 TestUA=77.12
Fold  9: BestEpoch= 50 TestLoss=1.3059 TestWA=76.95 TestUA=78.71
Fold 10: BestEpoch= 19 TestLoss=0.7716 TestWA=76.66 TestUA=77.08
Fold 11: BestEpoch= 24 TestLoss=1.0982 TestWA=72.35 TestUA=74.51
Fold 12: BestEpoch= 17 TestLoss=0.8392 TestWA=75.09 TestUA=78.78
Fold 13: BestEpoch= 45 TestLoss=0.8122 TestWA=81.70 TestUA=81.59
Fold 14: BestEpoch= 40 TestLoss=1.1100 TestWA=75.83 TestUA=76.30
Fold 15: BestEpoch= 18 TestLoss=0.8937 TestWA=72.61 TestUA=72.10
Fold 16: BestEpoch= 14 TestLoss=0.8786 TestWA=74.16 TestUA=74.97
Fold 17: BestEpoch= 49 TestLoss=0.8069 TestWA=82.20 TestUA=79.88
Fold 18: BestEpoch= 19 TestLoss=0.7338 TestWA=75.73 TestUA=78.25
Fold 19: BestEpoch= 20 TestLoss=0.8381 TestWA=72.88 TestUA=74.80
AVERAGE: BestEpoch=30.8 Loss=0.9474 WA=76.50 UA=77.34

## 2026-7-15-23-5 a5_full

settings: features_file=/data/yxf/IEMOCAP/IEMOCAP_multi345_regen200.pkl, lambda_clip=0.001, beta_text=0.02, class_weight_mode=none, label_aware_contrastive=False, softmax_wav_attention=False, fusion_delta_scale=0.2, disable_text_if_constant=True

Fold  0: BestEpoch= 17 TestLoss=0.6718 TestWA=78.46 TestUA=79.73
Fold  1: BestEpoch= 47 TestLoss=1.5469 TestWA=73.11 TestUA=75.57
Fold  2: BestEpoch= 19 TestLoss=0.8826 TestWA=76.75 TestUA=80.54
Fold  3: BestEpoch= 22 TestLoss=0.7099 TestWA=80.67 TestUA=80.51
Fold  4: BestEpoch= 64 TestLoss=1.3859 TestWA=76.15 TestUA=76.53
Fold  5: BestEpoch= 33 TestLoss=1.1965 TestWA=73.95 TestUA=74.08
Fold  6: BestEpoch= 21 TestLoss=1.1015 TestWA=75.75 TestUA=78.03
Fold  7: BestEpoch= 52 TestLoss=0.8359 TestWA=81.44 TestUA=78.71
Fold  8: BestEpoch= 21 TestLoss=0.8286 TestWA=76.34 TestUA=78.41
Fold  9: BestEpoch= 18 TestLoss=0.8564 TestWA=73.56 TestUA=74.52
Fold 10: BestEpoch= 33 TestLoss=0.9834 TestWA=75.94 TestUA=77.38
Fold 11: BestEpoch= 16 TestLoss=0.9707 TestWA=70.64 TestUA=72.76
Fold 12: BestEpoch= 37 TestLoss=1.3283 TestWA=76.01 TestUA=80.92
Fold 13: BestEpoch= 24 TestLoss=0.7419 TestWA=80.46 TestUA=80.97
Fold 14: BestEpoch= 39 TestLoss=1.1009 TestWA=75.20 TestUA=75.06
Fold 15: BestEpoch= 61 TestLoss=1.3972 TestWA=74.52 TestUA=74.00
Fold 16: BestEpoch= 18 TestLoss=0.9855 TestWA=74.75 TestUA=77.46
Fold 17: BestEpoch= 22 TestLoss=0.5934 TestWA=80.87 TestUA=76.65
Fold 18: BestEpoch= 19 TestLoss=0.7576 TestWA=76.80 TestUA=78.74
Fold 19: BestEpoch= 35 TestLoss=1.0988 TestWA=74.24 TestUA=77.35
AVERAGE: BestEpoch=30.9 Loss=0.9987 WA=76.28 UA=77.40

## 2026-7-16-23-38 a5_full

settings: features_file=/data/yxf/IEMOCAP/IEMOCAP_multi345_regen200.pkl, lambda_clip=0.001, beta_text=0.02, class_weight_mode=none, label_aware_contrastive=False, softmax_wav_attention=False, fusion_delta_scale=0.2, disable_text_if_constant=True

Fold  0: BestEpoch= 88 TestLoss=1.4614 TestWA=78.10 TestUA=79.68
Fold  1: BestEpoch= 16 TestLoss=0.8752 TestWA=71.97 TestUA=73.81
Fold  2: BestEpoch= 17 TestLoss=0.8238 TestWA=76.20 TestUA=78.83
Fold  3: BestEpoch= 29 TestLoss=0.7097 TestWA=81.91 TestUA=82.09
Fold  4: BestEpoch= 19 TestLoss=0.8185 TestWA=73.29 TestUA=73.88
Fold  5: BestEpoch= 38 TestLoss=1.2227 TestWA=74.14 TestUA=73.99
Fold  6: BestEpoch= 17 TestLoss=0.9790 TestWA=73.96 TestUA=76.25
Fold  7: BestEpoch= 17 TestLoss=0.5207 TestWA=79.55 TestUA=77.31
Fold  8: BestEpoch= 28 TestLoss=0.8688 TestWA=76.80 TestUA=78.41
Fold  9: BestEpoch= 34 TestLoss=1.1240 TestWA=75.42 TestUA=75.63
Fold 10: BestEpoch= 20 TestLoss=0.7415 TestWA=76.48 TestUA=78.46
Fold 11: BestEpoch= 15 TestLoss=0.9382 TestWA=71.59 TestUA=72.85
Fold 12: BestEpoch= 50 TestLoss=1.2883 TestWA=76.01 TestUA=76.51
Fold 13: BestEpoch= 28 TestLoss=0.8040 TestWA=80.25 TestUA=80.90
Fold 14: BestEpoch= 24 TestLoss=0.9939 TestWA=73.61 TestUA=74.19
Fold 15: BestEpoch= 84 TestLoss=1.7719 TestWA=73.75 TestUA=73.21
Fold 16: BestEpoch= 23 TestLoss=1.0695 TestWA=72.17 TestUA=74.82
Fold 17: BestEpoch= 11 TestLoss=0.4975 TestWA=82.01 TestUA=79.62
Fold 18: BestEpoch= 18 TestLoss=0.7298 TestWA=76.04 TestUA=77.78
Fold 19: BestEpoch= 35 TestLoss=1.1118 TestWA=73.73 TestUA=76.35
AVERAGE: BestEpoch=30.6 Loss=0.9675 WA=75.85 UA=76.73
