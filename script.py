import sounddevice as sd
from scipy.io.wavfile import write
import soundfile as sf
import librosa
from scipy.signal import butter, lfilter

# ========= Step 1: Record from Microphone =========
fs = 44100      # Sample rate
seconds = 5     # Duration of recording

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
