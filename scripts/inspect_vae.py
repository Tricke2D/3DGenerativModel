"""Inspect VAE checkpoint architecture."""
import torch
import torch.nn as nn

# Load checkpoint
checkpoint = torch.load('checkpoints/vae_improved.pt', map_location='cpu')
state_dict = checkpoint['model_state']

print("📊 VAE Checkpoint Keys:")
print("=" * 60)

# Group by layer index
encoder_keys = {}
decoder_keys = {}

for key in state_dict.keys():
    if 'encoder' in key:
        # Extract layer index
        if '.' in key:
            parts = key.split('.')
            if len(parts) >= 2 and parts[1].isdigit():
                idx = int(parts[1])
                if idx not in encoder_keys:
                    encoder_keys[idx] = []
                encoder_keys[idx].append(key)
    elif 'decoder' in key:
        if '.' in key:
            parts = key.split('.')
            if len(parts) >= 2 and parts[1].isdigit():
                idx = int(parts[1])
                if idx not in decoder_keys:
                    decoder_keys[idx] = []
                decoder_keys[idx].append(key)

print("Encoder layers:")
for idx in sorted(encoder_keys.keys()):
    for key in encoder_keys[idx]:
        print(f"  {key}: {state_dict[key].shape}")

print("\nDecoder layers:")
for idx in sorted(decoder_keys.keys()):
    for key in decoder_keys[idx]:
        print(f"  {key}: {state_dict[key].shape}")

# Try to determine architecture
print("\n" + "=" * 60)
print("📊 Architecture Summary:")

# Encoder
encoder_weights = [state_dict[k] for k in state_dict if 'encoder' in k and 'weight' in k]
print(f"Encoder weights: {len(encoder_weights)} layers")

# Decoder
decoder_weights = [state_dict[k] for k in state_dict if 'decoder' in k and 'weight' in k]
print(f"Decoder weights: {len(decoder_weights)} layers")

# fc_mu
print(f"fc_mu.weight: {state_dict['fc_mu.weight'].shape}")
print(f"fc_logvar.weight: {state_dict['fc_logvar.weight'].shape}")

# Count total parameters
total_params = sum(p.numel() for p in state_dict.values())
print(f"\nTotal parameters: {total_params:,}")