# CA-MSER Ablation Experiments

## Experiment matrix

All groups use the same regenerated PKL, speaker folds, seeds, optimizer,
training budget, auxiliary classifier weights, and residual scale.

| Group | Main model | InfoNCE | Fusion | KL |
|---|---|---:|---|---:|
| A0 | Original CA-MSER audio-only | Off | None | Off |
| A1 | BERT-feature text-only | Off | None | Off |
| A2 | Audio + text residual | Off | Equal-weight deterministic | Off |
| A3 | Audio + text residual | On | Equal-weight deterministic | Off |
| A4 | Audio + text residual | Off | Precision-weighted uncertainty | On |
| A5 | Audio + text residual | On | Precision-weighted uncertainty | On |

The A2-A5 groups all use `Ser_Model_A5Full`. This keeps the audio encoder,
text encoder, classifier heads, optimizer, and residual path fixed while only
changing the component under test.

## Important protocol note

The default runner preserves the released CA-MSER protocol:

```text
validation speaker == test speaker
```

This is intentional for comparison with the existing recorded runs, but the
reported test score is not an independent held-out estimate. Do not mix these
results with a future speaker-independent protocol in the same result table.

## Dry run

Inspect all resolved fold commands without loading PyTorch or the PKL:

```bash
cd /data/yxf/CA-MSER
python ablation_SER.py --groups A0 A1 A2 A3 A4 A5 --dry_run
```

## Recommended execution order

Run the inexpensive baselines first:

```bash
python -u ablation_SER.py --groups A0 A1 > ablation_A0_A1.log 2>&1
```

Then run the four controlled multimodal groups:

```bash
python -u ablation_SER.py --groups A2 A3 A4 A5 > ablation_A2_A5.log 2>&1
```

For a one-fold smoke test:

```bash
python -u ablation_SER.py \
  --groups A0 A1 A2 A3 A4 A5 \
  --speakers 1M \
  --repeat_kfold 1 \
  --num_epochs 2 \
  --audio_min_epochs 1 \
  --multimodal_min_epochs 1
```

## Result records

Each completed group is appended to:

```text
/data/yxf/CA-MSER/ablation_results_record.md
```

The record includes the full resolved settings, every fold's BestEpoch, Loss,
WA and UA, plus the group average. After all selected groups finish, the same
file receives an `ABLATION RUN SUMMARY` table comparing their fold count,
BestEpoch, Loss, WA and UA. The markers used by monitoring scripts are:

```text
ABLATION AVERAGE A5: BestEpoch=... Loss=... WA=... UA=...
ABLATION RUN COMPLETE: ... (A1, A2, A3, A4, A5)
```
