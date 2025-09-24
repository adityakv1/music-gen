import sounddevice as sd
from scipy.io.wavfile import write
import soundfile as sf
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, lfilter

# ========= Step 1: Record from Microphone =========
fs = 44100      # Sample rate
seconds = 10    # Duration of recording

print("🎙 Start humming...")
recording = sd.rec(int(seconds * fs), samplerate=fs, channels=1, dtype='int16')
sd.wait()
print("✅ Recording finished.")

# Save raw audio
write("hum_raw.wav", fs, recording)
print("💾 Saved raw audio: hum_raw.wav")

# ========= Step 2: Load recording =========
y, sr = librosa.load("hum_raw.wav", sr=None)

# ========= Step 3: Band-Pass Filter =========
def butter_bandpass(lowcut, highcut, sr, order=4):
    nyq = 0.5 * sr  # Nyquist frequency
    low, high = lowcut / nyq, highcut / nyq
    b, a = butter(order, [low, high], btype="band")
    return b, a

def bandpass_filter(data, lowcut, highcut, sr, order=4):
    b, a = butter_bandpass(lowcut, highcut, sr, order=order)
    return lfilter(b, a, data)

# Keep humming range (adjust if needed)
lowcut, highcut = 80.0, 1000.0
filtered = bandpass_filter(y, lowcut, highcut, sr)

# ========= Step 4: Save cleaned audio =========
sf.write("hum_clean.wav", filtered, sr)
print("💾 Saved cleaned audio: hum_clean.wav")

# ========= Step 5: Convert to Spectrogram =========
# Short-Time Fourier Transform
D = librosa.stft(filtered, n_fft=1024, hop_length=256)
S_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)

# Plot spectrogram
plt.figure(figsize=(10, 4))
librosa.display.specshow(S_db, sr=sr, hop_length=256,
                         x_axis="time", y_axis="hz", cmap="magma")
plt.colorbar(format="%+2.0f dB")
plt.title("Spectrogram of Cleaned Hum")
plt.tight_layout()
plt.show()

# Save spectrogram as image
plt.imsave("hum_spectrogram.png", S_db, cmap="magma")
print("💾 Saved spectrogram image: hum_spectrogram.png")
