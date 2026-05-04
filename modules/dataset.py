import torch
from torch.utils.data import Dataset
import librosa
import numpy as np
from spectrogram import cyclic_padding, audio_to_logmel, TARGET_SR

LABEL_MAP = {
    "normal": 0,
    "crackle": 1,
    "wheeze": 2,
    "both": 3
}

class ICBHIDataset(Dataset):
    def __init__(self, df):
        """
        df: DataFrame with columns:
            - wav_path: path to the .wav file
            - start_sec: start of the respiratory cycle
            - end_sec: end of the respiratory cycle
            - label: one of 'normal', 'crackle', 'wheeze', 'both'
        """
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # 1. Load the audio cycle (only the segment between start and end)
        audio, sr = librosa.load(
            row["wav_path"],
            sr=TARGET_SR,
            offset=row["start_sec"],
            duration=row["end_sec"] - row["start_sec"]
        )

        # 2. Apply cyclic padding to make it exactly 8 seconds
        audio = cyclic_padding(audio)

        # 3. Convert to log-mel spectrogram → shape (128, 251)
        logmel = audio_to_logmel(audio, sr=TARGET_SR)

        # 4. Add channel dimension → shape (1, 128, 251)
        logmel = torch.tensor(logmel, dtype=torch.float32).unsqueeze(0)

        # 5. Encode label as integer
        label = LABEL_MAP[row["label"]]
        label = torch.tensor(label, dtype=torch.long)

        return logmel, label