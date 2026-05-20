"""
Text feature extraction using pre-trained BERT model.
Extracts [CLS] token embeddings as text features from IEMOCAP transcriptions.
"""
import os
import re
import numpy as np
import torch
from typing import List, Dict
from transformers import BertTokenizer, BertModel


def _parse_transcript_file(transcript_path: str) -> Dict[str, str]:
    """
    Parse an IEMOCAP transcript file into {utterance_id: text} mapping.

    Format example:
        Ses01F_impro01_F000 [146.3700-151.1350]:	Yeah.
        Ses01F_impro01_F001 [151.1350-156.9700]:	I'd like the privilege...
    """
    utterance_texts = {}
    if not os.path.exists(transcript_path):
        return utterance_texts

    with open(transcript_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            match = re.match(r'(\S+)\s+\[[^\]]+\]:\s*(.*)', line)
            if match:
                utt_id = match.group(1)  # e.g., Ses01F_impro01_F000
                text = match.group(2)
                utterance_texts[utt_id] = text

    return utterance_texts


def _get_utterance_id_from_wav_path(wav_path: str) -> str:
    """Extract utterance ID from a wav path, e.g. 'Ses01F_impro01_F000' from '.../Ses01F_impro01_F000.wav'"""
    filename = os.path.basename(wav_path)
    utt_id, _ = os.path.splitext(filename)
    return utt_id


class TextFeatureExtractor:
    """
    Extract text features from transcriptions using BERT.

    Uses the [CLS] token from BERT's last hidden state as the sentence-level
    text representation.
    """
    def __init__(self, model_path='bert-base-uncased', max_length=128, device='cuda'):
        """
        Args:
            model_path: Path to local BERT model directory or 'bert-base-uncased' for HuggingFace Hub
        """
        self.tokenizer = BertTokenizer.from_pretrained(model_path)
        self.bert_model = BertModel.from_pretrained(model_path)
        self.max_length = max_length
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.bert_model.to(self.device)
        self.bert_model.eval()

    def extract(self, text: str) -> np.ndarray:
        """Extract feature for a single text."""
        encoded = self.tokenizer(
            text,
            padding='max_length',
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )

        input_ids = encoded['input_ids'].to(self.device)
        attention_mask = encoded['attention_mask'].to(self.device)

        with torch.no_grad():
            outputs = self.bert_model(input_ids=input_ids, attention_mask=attention_mask)
            text_feature = outputs.last_hidden_state[:, 0, :].squeeze(0).cpu().numpy()

        return text_feature

    def extract_batch(self, texts: List[str]) -> np.ndarray:
        """Extract features for multiple texts in batch."""
        if len(texts) == 0:
            return np.array([])

        encoded = self.tokenizer(
            texts,
            padding='max_length',
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )

        input_ids = encoded['input_ids'].to(self.device)
        attention_mask = encoded['attention_mask'].to(self.device)

        with torch.no_grad():
            outputs = self.bert_model(input_ids=input_ids, attention_mask=attention_mask)
            text_features = outputs.last_hidden_state[:, 0, :].cpu().numpy()

        return text_features


def extract_text_features_for_speaker(speaker_files: Dict, database_dir: str,
                                      text_extractor: TextFeatureExtractor = None) -> Dict:
    """
    Extract text features for all utterances of each speaker.

    Args:
        speaker_files: {speaker_id: [(wav_path, label), ...]}
        database_dir: Path to IEMOCAP dataset
        text_extractor: TextFeatureExtractor instance, creates new if None

    Returns:
        {speaker_id: {
            'utt_text': list of transcription strings,
            'utt_label': list of emotion labels,
            'text_features': ndarray [num_utt, 768]
        }}
    """
    if text_extractor is None:
        text_extractor = TextFeatureExtractor()

    speaker_text_data = {}

    for speaker_id, file_list in speaker_files.items():
        utt_texts = []
        utt_labels = []

        # Cache parsed transcript files to avoid re-parsing
        transcript_cache = {}

        for wav_path, emotion in file_list:
            parts = wav_path.split(os.sep)
            session_name = parts[-5]
            conversation_folder = parts[-3]
            speaker_letter = parts[-1][7]

            transcript_path = os.path.join(
                database_dir, session_name, "sentences", conversation_folder,
                "transcriptions", f"{conversation_folder}_{speaker_letter}.txt"
            )

            # Parse transcript file (cached per file)
            if transcript_path not in transcript_cache:
                transcript_cache[transcript_path] = _parse_transcript_file(transcript_path)

            # Get text for this specific utterance
            utt_id = _get_utterance_id_from_wav_path(wav_path)
            transcription = transcript_cache[transcript_path].get(utt_id, "")

            utt_texts.append(transcription)
            utt_labels.append(emotion)

        if utt_texts:
            text_features = text_extractor.extract_batch(utt_texts)
            speaker_text_data[speaker_id] = {
                'utt_text': utt_texts,
                'utt_label': utt_labels,
                'text_features': text_features
            }

    return speaker_text_data


def expand_text_features_to_segments(text_features: np.ndarray, seg_nums: np.ndarray) -> np.ndarray:
    """
    Expand utterance-level text features to segment-level.

    Each utterance is split into multiple segments. This function replicates
    the text feature for each segment.

    Args:
        text_features: [num_utt, 768]
        seg_nums: [num_utt] number of segments per utterance

    Returns:
        seg_text_features: [sum(seg_nums), 768]
    """
    seg_text_features = []
    for i, num_segs in enumerate(seg_nums):
        seg_text_features.extend([text_features[i]] * num_segs)
    return np.array(seg_text_features)
