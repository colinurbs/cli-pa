import openwakeword
from openwakeword.model import Model
import os
import glob

print("Testing openwakeword model loading...")

# Check local directory
print(f"Current directory: {os.getcwd()}")
onnx_files = glob.glob("*.onnx")
print(f"Local ONNX files: {onnx_files}")

try:
    print("Attempting to load 'hey_jarvis' directly...")
    # If local files exist, use the path
    if "hey_jarvis_v0.1.onnx" in onnx_files:
        model = Model(wakeword_models=["hey_jarvis_v0.1.onnx"])
        print("Success loading from local file!")
    else:
        # Try default
        model = Model(wakeword_models=["hey_jarvis"])
        print("Success loading by name!")
        
except Exception as e:
    print(f"Error loading model: {e}")
    
    # Try downloading again explicitly to a path
    try:
        print("Attempting explicit download...")
        openwakeword.utils.download_models() # Downloads to current dir?
        onnx_files = glob.glob("*.onnx")
        print(f"Local ONNX files after download: {onnx_files}")
    except Exception as e2:
        print(f"Download error: {e2}")
