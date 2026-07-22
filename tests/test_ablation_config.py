import argparse
import unittest

from ablation_SER import (
    ABLATION_GROUPS,
    build_train_argv,
    format_run_summary,
    summarize_group,
)


def make_args():
    return argparse.Namespace(
        features_file='/tmp/features.pkl',
        gpu=1,
        gpu_ids=['0'],
        num_epochs=100,
        audio_early_stop=8,
        multimodal_early_stop=20,
        audio_min_epochs=6,
        multimodal_min_epochs=20,
        batch_size=64,
        lr=1e-5,
        seed=111,
        class_weight_mode='none',
        head_lr_multiplier=10.0,
        wav2vec2_path='/tmp/wav2vec2',
        lambda_clip=0.001,
        beta_audio=0.2,
        beta_text=0.02,
        lambda_kl=1e-6,
        clip_temperature=0.07,
        fusion_delta_scale=0.2,
        label_aware_contrastive=False,
        softmax_wav_attention=False,
        freeze_wav2vec2=False,
    )


def option_value(argv, option):
    return argv[argv.index(option) + 1]


class AblationConfigTest(unittest.TestCase):
    def test_all_documented_groups_exist(self):
        self.assertEqual(set(ABLATION_GROUPS), {'A0', 'A1', 'A2', 'A3', 'A4', 'A5'})

    def test_baseline_model_switches(self):
        args = make_args()
        audio_argv = build_train_argv('A0', 0, '1M', 'a0', args)
        text_argv = build_train_argv('A1', 0, '1M', 'a1', args)

        self.assertNotIn('--use_text_model', audio_argv)
        self.assertNotIn('--text_only', audio_argv)
        self.assertIn('--text_only', text_argv)
        self.assertNotIn('--use_text_model', text_argv)

    def test_multimodal_groups_change_one_component_at_a_time(self):
        args = make_args()
        argv = {
            group: build_train_argv(group, 0, '1M', group, args)
            for group in ('A2', 'A3', 'A4', 'A5')
        }

        self.assertEqual(option_value(argv['A2'], '--fusion_mode'), 'deterministic')
        self.assertEqual(option_value(argv['A3'], '--fusion_mode'), 'deterministic')
        self.assertEqual(option_value(argv['A4'], '--fusion_mode'), 'uncertainty')
        self.assertEqual(option_value(argv['A5'], '--fusion_mode'), 'uncertainty')

        self.assertEqual(option_value(argv['A2'], '--lambda_clip'), '0.0')
        self.assertEqual(option_value(argv['A3'], '--lambda_clip'), '0.001')
        self.assertEqual(option_value(argv['A4'], '--lambda_clip'), '0.0')
        self.assertEqual(option_value(argv['A5'], '--lambda_clip'), '0.001')

        self.assertEqual(option_value(argv['A2'], '--lambda_kl'), '0.0')
        self.assertEqual(option_value(argv['A3'], '--lambda_kl'), '0.0')
        self.assertEqual(option_value(argv['A4'], '--lambda_kl'), '1e-06')
        self.assertEqual(option_value(argv['A5'], '--lambda_kl'), '1e-06')

    def test_completed_groups_have_machine_readable_run_summary(self):
        stats = [
            [None, 9, None, None, None, None, None, None, '1.0000', '70.00', '71.00'],
            [None, 19, None, None, None, None, None, None, '0.8000', '74.00', '75.00'],
        ]
        _, average_line, averages = summarize_group('A1', stats)
        summaries = {
            'A1': {
                **averages,
                'folds': len(stats),
            },
        }
        run_lines = format_run_summary('test-run', summaries)

        self.assertEqual(
            average_line,
            'ABLATION AVERAGE A1: BestEpoch=15.0 Loss=0.9000 WA=72.00 UA=73.00',
        )
        self.assertIn(
            '| A1 | text_only | 2 | 15.0 | 0.9000 | 72.00 | 73.00 |',
            run_lines,
        )
        self.assertEqual(
            run_lines[-1],
            'ABLATION RUN COMPLETE: test-run (A1)',
        )


if __name__ == '__main__':
    unittest.main()
