from faster_whisper import WhisperModel
import os

print("Testing faster-whisper isolation...")

try:
    model_size = "tiny.en"
    print(f"Loading Whisper Model ({model_size})...")
    # Run on CPU
    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    print("Model loaded successfully.")
    
    print("Transcribing dummy audio...")
    # We need a dummy audio file. I'll create a silent wav or just try to load one if I can.
    # Or just skip transcription if loading is what crashed it.
    # The user crash happened right after "Loading Whisper Model...", so loading might be enough to trigger it.
    
except Exception as e:
    print(f"Error: {e}")

print("Done.")
