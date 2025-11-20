import subprocess
import sys
import os

tests = [
    "test_quiet_memory.py",
    "test_search_quality.py",
    "test_chat_stream.py",
    "test_research_generation.py",
    # "test_voice_loading.py", # Skip voice tests as they might require hardware/downloads not present in CI env or might be slow
    # "test_whisper_crash.py"
]

print("🚀 Running All Tests...\n")
failed_tests = []

for test in tests:
    print(f"▶️  Running {test}...")
    try:
        # Run with timeout to prevent hangs
        result = subprocess.run(
            [sys.executable, test], 
            capture_output=True, 
            text=True, 
            timeout=120
        )
        
        if result.returncode == 0:
            print(f"✅ {test} PASSED")
        else:
            print(f"❌ {test} FAILED")
            print("--- Output ---")
            print(result.stdout)
            print(result.stderr)
            print("--------------")
            failed_tests.append(test)
            
    except subprocess.TimeoutExpired:
        print(f"⏰ {test} TIMED OUT")
        failed_tests.append(test)
    except Exception as e:
        print(f"❌ {test} ERROR: {e}")
        failed_tests.append(test)
    print("")

if failed_tests:
    print(f"\n❌ {len(failed_tests)} Tests Failed: {', '.join(failed_tests)}")
    sys.exit(1)
else:
    print("\n✅ All Tests Passed!")
    sys.exit(0)
