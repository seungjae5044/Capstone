import subprocess
import sys

def fix_coremltools():
    """Fix coremltools installation issues"""
    print("Fixing coremltools installation...")
    
    # Uninstall and reinstall coremltools
    commands = [
        [sys.executable, "-m", "pip", "uninstall", "-y", "coremltools"],
        [sys.executable, "-m", "pip", "install", "coremltools==7.2"],
        [sys.executable, "-m", "pip", "install", "torch==2.1.0", "torchvision==0.16.0"],
        [sys.executable, "-m", "pip", "install", "scikit-learn==1.3.0"]
    ]
    
    for cmd in commands:
        print(f"Running: {' '.join(cmd)}")
        try:
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode != 0:
                print(f"Warning: {result.stderr}")
        except Exception as e:
            print(f"Error: {e}")
    
    print("Dependencies fixed!")

if __name__ == "__main__":
    fix_coremltools()