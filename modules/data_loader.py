import os
import glob
import pandas as pd
from sklearn.model_selection import train_test_split


def extract_cycles(audio_dir):
    records = []
    wav_files = glob.glob(os.path.join(audio_dir, "*.wav"))

    for wav_path in wav_files:
        basename = os.path.splitext(os.path.basename(wav_path))[0]
        txt_path = os.path.join(audio_dir, basename + ".txt")
        if not os.path.exists(txt_path):
            continue
        patient_id = basename.split("_")[0]
        df_ann = pd.read_csv(txt_path, sep="\t", header=None,
                             names=["start_sec", "end_sec", "crackles", "wheezes"])
        for _, row in df_ann.iterrows():
            c, w = int(row["crackles"]), int(row["wheezes"])
            if c == 0 and w == 0:
                label = "normal"
            elif c == 1 and w == 0:
                label = "crackle"
            elif c == 0 and w == 1:
                label = "wheeze"
            else:
                label = "both"
            records.append({
                "patient_id": patient_id,
                "wav_path": wav_path,
                "start_sec": row["start_sec"],
                "end_sec": row["end_sec"],
                "label": label
            })

    full_df = pd.DataFrame(records)
    unique_patients = full_df["patient_id"].unique()

    train_patients, temp_patients = train_test_split(unique_patients, test_size=0.30, random_state=42)
    val_patients, test_patients = train_test_split(temp_patients, test_size=0.6667, random_state=42)

    train_df = full_df[full_df["patient_id"].isin(train_patients)].reset_index(drop=True)
    val_df = full_df[full_df["patient_id"].isin(val_patients)].reset_index(drop=True)
    test_df = full_df[full_df["patient_id"].isin(test_patients)].reset_index(drop=True)

    return train_df, val_df, test_df