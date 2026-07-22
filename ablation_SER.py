import argparse
import json
import os
import time


SPEAKER_IDS = ['1M', '1F', '2M', '2F', '3M', '3F', '4M', '4F', '5M', '5F']

ABLATION_GROUPS = {
    'A0': {
        'name': 'audio_only',
        'model': 'audio',
        'fusion_mode': 'none',
        'use_clip': False,
        'use_uncertainty': False,
    },
    'A1': {
        'name': 'text_only',
        'model': 'text',
        'fusion_mode': 'none',
        'use_clip': False,
        'use_uncertainty': False,
    },
    'A2': {
        'name': 'residual_fusion',
        'model': 'a5',
        'fusion_mode': 'deterministic',
        'use_clip': False,
        'use_uncertainty': False,
    },
    'A3': {
        'name': 'residual_fusion_clip',
        'model': 'a5',
        'fusion_mode': 'deterministic',
        'use_clip': True,
        'use_uncertainty': False,
    },
    'A4': {
        'name': 'residual_uncertainty',
        'model': 'a5',
        'fusion_mode': 'uncertainty',
        'use_clip': False,
        'use_uncertainty': True,
    },
    'A5': {
        'name': 'full',
        'model': 'a5',
        'fusion_mode': 'uncertainty',
        'use_clip': True,
        'use_uncertainty': True,
    },
}


def parse_cli():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description='Run controlled A0-A5 CA-MSER ablation experiments.',
    )
    parser.add_argument(
        '--groups',
        nargs='+',
        choices=sorted(ABLATION_GROUPS),
        default=sorted(ABLATION_GROUPS),
        help='Ablation groups to run in order.',
    )
    parser.add_argument(
        '--features_file',
        default='/data/yxf/IEMOCAP/IEMOCAP_multi345_regen200.pkl',
    )
    parser.add_argument('--speakers', nargs='+', default=SPEAKER_IDS)
    parser.add_argument('--repeat_kfold', type=int, default=2)
    parser.add_argument('--num_epochs', type=int, default=100)
    parser.add_argument('--audio_early_stop', type=int, default=8)
    parser.add_argument('--multimodal_early_stop', type=int, default=20)
    parser.add_argument('--audio_min_epochs', type=int, default=6)
    parser.add_argument('--multimodal_min_epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--seed', type=int, default=111)
    parser.add_argument('--gpu', type=int, default=1)
    parser.add_argument('--gpu_ids', nargs='+', default=['0'])
    parser.add_argument(
        '--wav2vec2_path',
        default='/data/yxf/CA-MSER-BERT/features_extraction/pretrained_model/wav2vec2-base-960h',
    )
    parser.add_argument('--lambda_clip', type=float, default=0.001)
    parser.add_argument('--beta_audio', type=float, default=0.2)
    parser.add_argument('--beta_text', type=float, default=0.02)
    parser.add_argument('--lambda_kl', type=float, default=1e-6)
    parser.add_argument('--clip_temperature', type=float, default=0.07)
    parser.add_argument('--head_lr_multiplier', type=float, default=10.0)
    parser.add_argument('--fusion_delta_scale', type=float, default=0.2)
    parser.add_argument(
        '--class_weight_mode',
        choices=['none', 'inverse', 'inverse_sqrt'],
        default='none',
    )
    parser.add_argument('--label_aware_contrastive', action='store_true')
    parser.add_argument('--softmax_wav_attention', action='store_true')
    parser.add_argument('--freeze_wav2vec2', action='store_true')
    parser.add_argument(
        '--record_results_path',
        default='ablation_results_record.md',
    )
    parser.add_argument(
        '--dry_run',
        action='store_true',
        help='Print resolved folds and parameters without loading the PKL.',
    )
    return parser.parse_args()


def group_loss_settings(group_id, args):
    group = ABLATION_GROUPS[group_id]
    return {
        'lambda_clip': args.lambda_clip if group['use_clip'] else 0.0,
        'lambda_kl': args.lambda_kl if group['use_uncertainty'] else 0.0,
        'beta_audio': args.beta_audio,
        'beta_text': args.beta_text,
    }


def build_train_argv(group_id, repeat_idx, speaker_id, save_label, args):
    group = ABLATION_GROUPS[group_id]
    loss_settings = group_loss_settings(group_id, args)
    is_audio = group['model'] == 'audio'

    train_argv = [
        args.features_file,
        '--repeat_idx', str(repeat_idx),
        '--val_id', speaker_id,
        '--test_id', speaker_id,
        '--gpu', str(args.gpu),
        '--gpu_ids', *args.gpu_ids,
        '--num_epochs', str(args.num_epochs),
        '--early_stop', str(
            args.audio_early_stop if is_audio else args.multimodal_early_stop),
        '--min_epochs', str(
            args.audio_min_epochs if is_audio else args.multimodal_min_epochs),
        '--batch_size', str(args.batch_size),
        '--lr', str(args.lr),
        '--seed', str(args.seed + repeat_idx * 100),
        '--save_label', save_label,
        '--class_weight_mode', args.class_weight_mode,
        '--pretrained',
    ]

    if group['model'] == 'text':
        train_argv.extend([
            '--text_only',
            '--head_lr_multiplier', str(args.head_lr_multiplier),
            '--disable_text_if_constant',
        ])
    elif group['model'] == 'a5':
        train_argv.extend([
            '--use_text_model',
            '--wav2vec2_path', args.wav2vec2_path,
            '--lambda_clip', str(loss_settings['lambda_clip']),
            '--beta_audio', str(loss_settings['beta_audio']),
            '--beta_text', str(loss_settings['beta_text']),
            '--lambda_kl', str(loss_settings['lambda_kl']),
            '--clip_temperature', str(args.clip_temperature),
            '--head_lr_multiplier', str(args.head_lr_multiplier),
            '--fusion_delta_scale', str(args.fusion_delta_scale),
            '--fusion_mode', group['fusion_mode'],
            '--diagnose_a5_branches',
            '--disable_text_if_constant',
        ])
        if args.label_aware_contrastive:
            train_argv.append('--label_aware_contrastive')
        if args.softmax_wav_attention:
            train_argv.append('--softmax_wav_attention')
        if args.freeze_wav2vec2:
            train_argv.append('--freeze_wav2vec2')

    return train_argv


def summarize_group(group_id, stats):
    n_folds = len(stats)
    if n_folds == 0:
        raise ValueError(f'No completed folds for {group_id}')

    result_lines = []
    totals = {
        'best_epoch': 0.0,
        'loss': 0.0,
        'wa': 0.0,
        'ua': 0.0,
    }
    for index, stat in enumerate(stats):
        fold_line = (
            f"Fold {index:2d}: BestEpoch={stat[1] + 1:3d} "
            f"TestLoss={stat[8]} TestWA={stat[9]} TestUA={stat[10]}"
        )
        result_lines.append(fold_line)
        totals['best_epoch'] += stat[1] + 1
        totals['loss'] += float(stat[8])
        totals['wa'] += float(stat[9])
        totals['ua'] += float(stat[10])

    averages = {
        metric: value / n_folds
        for metric, value in totals.items()
    }
    average_line = (
        f"ABLATION AVERAGE {group_id}: "
        f"BestEpoch={averages['best_epoch']:.1f} "
        f"Loss={averages['loss']:.4f} "
        f"WA={averages['wa']:.2f} "
        f"UA={averages['ua']:.2f}"
    )
    return result_lines, average_line, averages


def record_group(group_id, run_id, args, result_lines, average_line):
    group = ABLATION_GROUPS[group_id]
    settings = {
        'features_file': args.features_file,
        'protocol': 'legacy_same_speaker_val_test',
        'repeat_kfold': args.repeat_kfold,
        'speakers': args.speakers,
        'num_epochs': args.num_epochs,
        'batch_size': args.batch_size,
        'lr': args.lr,
        'base_seed': args.seed,
        'model': group['model'],
        'fusion_mode': group['fusion_mode'],
        'fusion_delta_scale': args.fusion_delta_scale,
        'class_weight_mode': args.class_weight_mode,
        'label_aware_contrastive': args.label_aware_contrastive,
        'softmax_wav_attention': args.softmax_wav_attention,
        **group_loss_settings(group_id, args),
    }
    header = f"## {run_id} {group_id}_{group['name']}"
    block = '\n'.join([
        '',
        header,
        '',
        f"settings: `{json.dumps(settings, sort_keys=True)}`",
        '',
        *result_lines,
        average_line,
        '',
    ])

    existing = ''
    if os.path.exists(args.record_results_path):
        with open(args.record_results_path, 'r', encoding='utf-8') as fin:
            existing = fin.read()
    if header not in existing:
        with open(args.record_results_path, 'a', encoding='utf-8') as fout:
            fout.write(block)
        print(f"Recorded {group_id} results to {args.record_results_path}")


def format_run_summary(run_id, summaries):
    lines = [
        'ABLATION RUN SUMMARY',
        f'Run ID: {run_id}',
        '',
        '| Group | Configuration | Folds | BestEpoch | Loss | WA | UA |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for group_id, summary in summaries.items():
        group = ABLATION_GROUPS[group_id]
        lines.append(
            f"| {group_id} | {group['name']} | {summary['folds']} "
            f"| {summary['best_epoch']:.1f} | {summary['loss']:.4f} "
            f"| {summary['wa']:.2f} | {summary['ua']:.2f} |"
        )
    lines.extend([
        '',
        f"ABLATION RUN COMPLETE: {run_id} ({', '.join(summaries)})",
    ])
    return lines


def record_run_summary(run_id, args, summaries):
    summary_lines = format_run_summary(run_id, summaries)
    print('\n' + '=' * 72)
    print('\n'.join(summary_lines))
    print('=' * 72)

    header = f'## {run_id} ABLATION_RUN_SUMMARY'
    block = '\n'.join(['', header, '', *summary_lines, ''])
    existing = ''
    if os.path.exists(args.record_results_path):
        with open(args.record_results_path, 'r', encoding='utf-8') as fin:
            existing = fin.read()
    if header not in existing:
        with open(args.record_results_path, 'a', encoding='utf-8') as fout:
            fout.write(block)
        print(f"Recorded run summary to {args.record_results_path}")


def run_group(group_id, run_id, args):
    group = ABLATION_GROUPS[group_id]
    stats = []
    train_ser = None
    parse_arguments = None
    if not args.dry_run:
        import train_ser as train_ser_module
        from train_ser import parse_arguments as parse_train_arguments

        train_ser = train_ser_module
        parse_arguments = parse_train_arguments

    print('\n' + '=' * 72)
    print(f"ABLATION GROUP {group_id}: {group['name']}")
    print('=' * 72)

    for repeat_idx in range(args.repeat_kfold):
        for speaker_id in args.speakers:
            fold_label = (
                f"{run_id}_{group_id}_{group['name']}_"
                f"rep{repeat_idx}_val{speaker_id}_test{speaker_id}"
            )
            train_argv = build_train_argv(
                group_id,
                repeat_idx,
                speaker_id,
                fold_label,
                args,
            )
            if args.dry_run:
                print('train_ser.py ' + ' '.join(train_argv))
                continue

            stat = train_ser.main(parse_arguments(train_argv))
            stats.append(stat)
            try:
                os.remove(fold_label + '.pth')
            except FileNotFoundError:
                pass

    if args.dry_run:
        return None

    result_lines, average_line, averages = summarize_group(group_id, stats)
    print('\n'.join(result_lines))
    print(average_line)
    record_group(group_id, run_id, args, result_lines, average_line)
    return {
        **averages,
        'folds': len(stats),
    }


def main():
    args = parse_cli()
    unknown_speakers = sorted(set(args.speakers) - set(SPEAKER_IDS))
    if unknown_speakers:
        raise ValueError(f"Unknown speaker IDs: {unknown_speakers}")
    if args.repeat_kfold < 1:
        raise ValueError('repeat_kfold must be at least 1')

    run_id = time.strftime('%Y-%m-%d-%H-%M-%S')
    print(f"Ablation run id: {run_id}")
    print(f"Groups: {args.groups}")
    print("Protocol: legacy same-speaker validation/test")

    summaries = {}
    for group_id in args.groups:
        summary = run_group(group_id, run_id, args)
        if summary is not None:
            summaries[group_id] = summary

    if summaries:
        record_run_summary(run_id, args, summaries)


if __name__ == '__main__':
    main()
