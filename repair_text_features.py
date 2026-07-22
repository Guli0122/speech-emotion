import argparse
import os
import pickle
import sys

import numpy as np


PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
FEATURES_DIR = os.path.join(PROJECT_DIR, "features_extraction")
if FEATURES_DIR not in sys.path:
    sys.path.insert(0, FEATURES_DIR)

from database import SER_DATABASES  # noqa: E402
from extract_text import TextFeatureExtractor, _lookup_transcription  # noqa: E402


DEFAULT_EMOT_MAP = {'ang': 0, 'sad': 1, 'hap': 2, 'exc': 2, 'neu': 3}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Repair utt_text/text_features in an existing IEMOCAP feature pkl without re-extracting audio.")
    parser.add_argument("--input_pkl", required=True)
    parser.add_argument("--output_pkl", required=True)
    parser.add_argument("--dataset_dir", required=True)
    parser.add_argument("--bert_model", required=True)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--max_empty_ratio", type=float, default=0.2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def extract_in_batches(extractor, texts, batch_size):
    chunks = []
    for start in range(0, len(texts), batch_size):
        chunks.append(extractor.extract_batch(texts[start:start + batch_size]))
    return np.vstack(chunks).astype(np.float32)


def main():
    args = parse_args()
    if os.path.exists(args.output_pkl) and not args.overwrite:
        raise FileExistsError(f"{args.output_pkl} exists; pass --overwrite to replace it.")

    with open(args.input_pkl, "rb") as fin:
        features_data = pickle.load(fin)

    database = SER_DATABASES["IEMOCAP"](
        args.dataset_dir,
        emot_map=DEFAULT_EMOT_MAP,
        include_scripted=True,
    )
    speaker_files = database.get_files()

    extractor = TextFeatureExtractor(model_path=args.bert_model, device=args.device)
    repaired = 0

    for speaker_id in sorted(features_data.keys()):
        if speaker_id not in speaker_files:
            raise KeyError(f"Speaker {speaker_id} is missing from database file list.")

        pkl_labels = list(map(int, features_data[speaker_id]["utter_label"]))
        file_labels = [int(label) for _, label in speaker_files[speaker_id]]
        if pkl_labels != file_labels:
            raise ValueError(
                f"Label sequence mismatch for speaker {speaker_id}; refusing to attach text features."
            )

        transcript_cache = {}
        texts = [
            _lookup_transcription(wav_path, args.dataset_dir, transcript_cache)
            for wav_path, _ in speaker_files[speaker_id]
        ]
        empty_count = sum(1 for text in texts if not text.strip())
        empty_ratio = empty_count / max(len(texts), 1)
        print(
            f"{speaker_id}: {len(texts)} utterances, "
            f"{empty_count} empty transcripts ({empty_ratio * 100:.2f}%)"
        )
        if empty_ratio > args.max_empty_ratio:
            raise RuntimeError(
                f"Too many empty transcripts for speaker {speaker_id}: "
                f"{empty_count}/{len(texts)}"
            )

        text_features = extract_in_batches(extractor, texts, args.batch_size)
        if text_features.shape[0] != len(pkl_labels):
            raise ValueError(
                f"Speaker {speaker_id} got {text_features.shape[0]} text features "
                f"for {len(pkl_labels)} utterances."
            )

        features_data[speaker_id]["utt_text"] = texts
        features_data[speaker_id]["text_features"] = text_features
        repaired += len(texts)

    with open(args.output_pkl, "wb") as fout:
        pickle.dump(features_data, fout)

    print(f"Repaired text features for {repaired} utterances.")
    print(f"Saved: {args.output_pkl}")


if __name__ == "__main__":
    main()
