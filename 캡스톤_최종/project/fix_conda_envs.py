#!/usr/bin/env python3
"""
Fix conda environment issues and install missing dependencies
"""
import subprocess
import sys

def run_command(cmd):
    """Run command and return result"""
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        return result.returncode == 0, result.stdout, result.stderr
    except Exception as e:
        return False, "", str(e)

def fix_interface_env():
    """Fix interface environment"""
    print("🔧 Fixing interface environment...")
    
    commands = [
        "source ~/.zshrc && conda activate interface && pip install flask flask-socketio reportlab gevent",
        "source ~/.zshrc && conda activate interface && pip install python-socketio python-engineio"
    ]
    
    for cmd in commands:
        success, stdout, stderr = run_command(cmd)
        if success:
            print("✅ Interface dependencies installed")
        else:
            print(f"❌ Failed: {stderr}")

def fix_diart_env():
    """Fix diart environment"""  
    print("🔧 Checking diart environment...")
    
    # Test if whisper and sounddevice are available
    cmd = "source ~/.zshrc && conda activate diart && python -c 'import whisper, sounddevice; print(\"OK\")'"
    success, stdout, stderr = run_command(cmd)
    
    if not success:
        print("Installing missing diart dependencies...")
        install_cmd = "source ~/.zshrc && conda activate diart && pip install openai-whisper sounddevice"
        run_command(install_cmd)
    else:
        print("✅ Diart dependencies OK")

def fix_llm_env():
    """Fix LLM environment"""
    print("🔧 Checking LLM environment...")
    
    # Test basic imports
    cmd = "source ~/.zshrc && conda activate llm && python -c 'import torch; print(\"OK\")'"
    success, stdout, stderr = run_command(cmd)
    
    if success:
        print("✅ LLM dependencies OK")
    else:
        print("❌ LLM environment needs attention")

def main():
    print("🛠️  Fixing Conda Environment Issues")
    print("=" * 40)
    
    fix_interface_env()
    fix_diart_env() 
    fix_llm_env()
    
    print("\n✨ Environment fixes completed!")
    print("Now run: python test_simple.py")

if __name__ == "__main__":
    main()