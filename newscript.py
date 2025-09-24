import sounddevice as sd
from scipy.io.wavfile import write
import soundfile as sf
import librosa
import librosa.display
from scipy.signal import butter, lfilter
import matplotlib.pyplot as plt
import numpy as np

# ======== Step 1: Record audio ========
fs = 44100
seconds = 5
print("🎙 Start humming...")
recording = sd.rec(int(seconds * fs), samplerate=fs, channels=1, dtype='int16')
sd.wait()
print("✅ Recording finished.")

write("hum_raw.wav", fs, recording)
print("💾 Saved raw audio: hum_raw.wav")

# ======== Step 2: Load audio ========
y, sr = librosa.load("hum_raw.wav", sr=None)

# ======== Step 3: Band-pass filter ========
def butter_bandpass(lowcut, highcut, sr, order=4):
    nyq = 0.5 * sr
    low, high = lowcut / nyq, highcut / nyq
    b, a = butter(order, [low, high], btype="band")
    return b, a

def bandpass_filter(data, lowcut, highcut, sr, order=4):
    b, a = butter_bandpass(lowcut, highcut, sr, order=order)
    return lfilter(b, a, data)

lowcut, highcut = 80.0, 1000.0
y_filtered = bandpass_filter(y, lowcut, highcut, sr)

sf.write("hum_clean.wav", y_filtered, sr)
print("💾 Saved cleaned audio: hum_clean.wav")

# ======== Step 4: Plot waveforms ========
plt.figure(figsize=(12, 6))

plt.subplot(2,1,1)
plt.plot(y, color='gray')
plt.title("Raw Audio (With Noise)")
plt.xlabel("Samples")
plt.ylabel("Amplitude")

plt.subplot(2,1,2)
plt.plot(y_filtered, color='blue')
plt.title("Cleaned Audio (Band-pass Filtered)")
plt.xlabel("Samples")
plt.ylabel("Amplitude")

plt.tight_layout()
plt.show()

# ======== Step 5: Plot spectrograms ========
plt.figure(figsize=(12,6))

plt.subplot(2,1,1)
S_raw = librosa.stft(y)
S_db_raw = librosa.amplitude_to_db(np.abs(S_raw), ref=np.max)
librosa.display.specshow(S_db_raw, sr=sr, x_axis='time', y_axis='hz', cmap='magma')
plt.colorbar(format='%+2.0f dB')
plt.title("Raw Audio Spectrogram")

plt.subplot(2,1,2)
S_filt = librosa.stft(y_filtered)
S_db_filt = librosa.amplitude_to_db(np.abs(S_filt), ref=np.max)
librosa.display.specshow(S_db_filt, sr=sr, x_axis='time', y_axis='hz', cmap='magma')
plt.colorbar(format='%+2.0f dB')
plt.title("Filtered Audio Spectrogram")

plt.tight_layout()
plt.show()
