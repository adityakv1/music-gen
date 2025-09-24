from transformers import AutoProcessor, MusicgenForConditionalGeneration
import torch
import torchaudio
import numpy as np

# Load processor & model
processor = AutoProcessor.from_pretrained("facebook/musicgen-small")
model = MusicgenForConditionalGeneration.from_pretrained("facebook/musicgen-small")

# Load your melody file
melody_file = "hum_clean.wav"
wav_data, sr = torchaudio.load(melody_file)

# Convert to mono if stereo
if wav_data.shape[0] > 1:
    wav_data = torch.mean(wav_data, dim=0)
else:
    wav_data = wav_data.squeeze(0)

# Resample to 32kHz
if sr != 32000:
    resampler = torchaudio.transforms.Resample(sr, 32000)
    wav_data = resampler(wav_data)

# Prepare inputs
text_prompt = ["A Bollywood style romantic song with tabla and strings"]
inputs = processor(
    audio=wav_data,
    sampling_rate=32000,
    text=text_prompt,
    return_tensors="pt"
)

# Generate tokens
print("Generating song... This might take a while on CPU.")
with torch.no_grad():
    generated_ids = model.generate(**inputs, max_new_tokens=2048)

# Decode tokens → waveform
decoded_outputs = processor.batch_decode(
    generated_ids,
    output_audio=True,
    sampling_rate=32000
)

generated_audio = np.array(decoded_outputs[0]).squeeze()

# Convert to torch tensor with shape [channels, samples]
generated_audio = np.array(decoded_outputs[0]).squeeze()  # [1, samples]
waveform = torch.tensor(generated_audio, dtype=torch.float32).unsqueeze(0)
print("Final waveform shape:", waveform.shape) 
# Save as WAV
output_file = "generate_son.wav"
torchaudio.save(output_file, waveform, 32000)

print(f"✅ Song saved to {output_file}")
