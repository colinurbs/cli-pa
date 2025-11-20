import os
# Set OMP_NUM_THREADS to 1 to avoid conflicts between libraries (must be before imports)
os.environ["OMP_NUM_THREADS"] = "1"

import openwakeword
from openwakeword.model import Model
import sounddevice as sd
import numpy as np
from faster_whisper import WhisperModel
import time
import threading
import queue
import scipy.io.wavfile as wav

class VoiceAssistant:
    def __init__(self, wake_word="hey_jarvis", model_size="tiny.en"):
        self.wake_word = wake_word
        self.is_listening = False
        self.audio_queue = queue.Queue()
        self.sample_rate = 16000
        self.chunk_size = 1280 # 80ms
        
        print(f"Loading Whisper Model ({model_size})...")
        # Run on CPU for compatibility, or "cuda" if available
        self.whisper = WhisperModel(model_size, device="cpu", compute_type="int8")
        
        print("Loading Wake Word Model...")
        # Ensure models are downloaded (ignores return value)
        try:
            openwakeword.utils.download_models()
        except:
            pass # Might fail if offline, but maybe models are cached
        
        try:
            self.ww_model = Model(wakeword_models=[wake_word])
        except Exception as e:
            print(f"Warning: Could not load '{wake_word}': {e}")
            print("Falling back to 'alexa'...")
            self.wake_word = "alexa"
            self.ww_model = Model(wakeword_models=["alexa"])
        
        print("Voice Assistant Ready.")

    def _audio_callback(self, indata, frames, time, status):
        if status:
            print(status)
        self.audio_queue.put(indata.copy())

    def listen_loop(self, callback_function):
        """
        Continuously listens for wake word, then records command, transcribes, and calls callback.
        """
        self.is_listening = True
        
        # Start audio stream
        with sd.InputStream(samplerate=self.sample_rate, 
                            blocksize=self.chunk_size, 
                            channels=1, 
                            callback=self._audio_callback):
            
            print(f"Listening for '{self.wake_word}'... (Press Ctrl+C to stop)")
            
            buffer = []
            recording_mode = False
            silence_counter = 0
            command_buffer = []
            
            while self.is_listening:
                try:
                    chunk = self.audio_queue.get(timeout=1)
                    # chunk is (frames, channels), we need flat array for openwakeword
                    # openwakeword expects int16 or float32. sounddevice gives float32 by default.
                    # openwakeword expects (batch, samples) or just samples
                    
                    audio_data = chunk.flatten()
                    
                    if not recording_mode:
                        # Feed to wake word model
                        # Model expects int16 usually? No, it handles float32 if normalized.
                        # Actually openwakeword expects 16-bit PCM usually.
                        # Let's convert to int16 for safety as that's what it's trained on mostly.
                        audio_int16 = (audio_data * 32767).astype(np.int16)
                        
                        prediction = self.ww_model.predict(audio_int16)
                        
                        # Check if wake word detected
                        for mdl in self.ww_model.prediction_buffer.keys():
                            # Increased threshold to 0.75 to reduce false positives
                            if self.ww_model.prediction_buffer[mdl][-1] > 0.75:
                                print(f"\nWake Word Detected: {mdl}!")
                                recording_mode = True
                                command_buffer = []
                                print("Listening for command...")
                                # Play a beep here if possible
                    else:
                        # We are recording the command
                        command_buffer.append(audio_data)
                        
                        # Simple VAD (Voice Activity Detection) based on amplitude
                        volume = np.linalg.norm(audio_data) * 10
                        if volume < 5: # Silence threshold
                            silence_counter += 1
                        else:
                            silence_counter = 0
                            
                        # Stop after 2 seconds of silence or 10 seconds max
                        if silence_counter > (2 * self.sample_rate / self.chunk_size) or len(command_buffer) > (10 * self.sample_rate / self.chunk_size):
                            print("Processing command...")
                            recording_mode = False
                            silence_counter = 0
                            
                            # Transcribe
                            full_audio = np.concatenate(command_buffer)
                            self._transcribe_and_execute(full_audio, callback_function)
                            print(f"\nListening for '{self.wake_word}'...")
                            
                except queue.Empty:
                    continue
                except KeyboardInterrupt:
                    break

    def _transcribe_and_execute(self, audio_data, callback):
        # Whisper expects float32 array, which we have.
        # But faster-whisper might want a file or a specific buffer format.
        # It accepts a numpy array.
        
        segments, info = self.whisper.transcribe(audio_data, beam_size=5)
        
        text = ""
        for segment in segments:
            text += segment.text
            
        text = text.strip()
        if text:
            print(f"Heard: {text}")
            callback(text)
        else:
            print("Heard silence.")

if __name__ == "__main__":
    # Test
    def print_msg(msg):
        print(f"Callback: {msg}")
        
    va = VoiceAssistant()
    try:
        va.listen_loop(print_msg)
    except KeyboardInterrupt:
        pass
