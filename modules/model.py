import torch
import torch.nn as nn
from transformers import ASTForAudioClassification, ASTConfig

def build_model(num_classes=4, pretrained=True):
    """
    Loads the pretrained AST model adapted for our spectrogram size (128, 251).
    """
    if pretrained:
        model = ASTForAudioClassification.from_pretrained(
            "MIT/ast-finetuned-audioset-10-10-0.4593",
            num_labels=num_classes,
            ignore_mismatched_sizes=True,
            # Tell the model our exact spectrogram dimensions
            max_length=251,        # time frames
            num_mel_bins=128,      # frequency bins
        )
    else:
        config = ASTConfig(
            num_labels=num_classes,
            max_length=251,
            num_mel_bins=128,
        )
        model = ASTForAudioClassification(config)

    return model


if __name__ == "__main__":
    model = build_model(num_classes=4)

    dummy_input = torch.randn(2, 128, 251)
    output = model(input_values=dummy_input)

    print("Output logits shape:", output.logits.shape)  # expected: (2, 4)
    print("Model loaded successfully!")