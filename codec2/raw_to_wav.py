import wave

# The exact audio parameters Codec2 uses
sample_rate = 8000
channels = 1
sample_width = 2  # 16-bit audio = 2 bytes per sample

# 1. Read the raw data
with open('build/output.raw', 'rb') as raw_file:
    raw_data = raw_file.read()

# 2. Write it into a WAV file with the correct header
with wave.open('build/output.wav', 'wb') as wav_file:
    wav_file.setnchannels(channels)
    wav_file.setsampwidth(sample_width)
    wav_file.setframerate(sample_rate)
    wav_file.writeframes(raw_data)

print("Successfully converted output.raw to output.wav!")