import numpy as np
import librosa
import matplotlib.pyplot as plt

TARGET_SR = 16000
TARGET_DURATION = 8
TARGET_LENGTH = TARGET_SR * TARGET_DURATION


def cyclic_padding(audio):
    if len(audio) == 0:
        return np.zeros(TARGET_LENGTH)

    if len(audio) >= TARGET_LENGTH:
        return audio[:TARGET_LENGTH]

    repeat_count = TARGET_LENGTH // len(audio) + 1
    audio = np.tile(audio, repeat_count)

    return audio[:TARGET_LENGTH]


def audio_to_logmel(audio, sr=TARGET_SR):
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_fft=1024,
        hop_length=512,
        n_mels=128,
        fmax=8000
    )

    logmel = librosa.power_to_db(mel, ref=np.max)

    # normalisation
    logmel = (logmel - logmel.mean()) / (logmel.std() + 1e-8)

    return logmel


def plot_spectrogram(logmel, title="Log-Mel Spectrogram"):
    plt.figure(figsize=(10, 4))
    plt.imshow(logmel, aspect='auto', origin='lower', cmap='viridis')
    plt.title(title)
    plt.colorbar(format='%+2.0f dB')
    plt.xlabel("Time")
    plt.ylabel("Mel Frequency")
    plt.tight_layout()
    plt.show()
if __name__ == "__main__":
    import librosa

    test_file = "data/ICBHI_final_database/101_1b1_Al_sc_Meditron.wav"

    audio, sr = librosa.load(test_file, sr=TARGET_SR)

    # prendre un petit segment pour test
    audio = audio[:40000]

    audio = cyclic_padding(audio)

    logmel = audio_to_logmel(audio)

    print("Shape:", logmel.shape)

    plot_spectrogram(logmel)