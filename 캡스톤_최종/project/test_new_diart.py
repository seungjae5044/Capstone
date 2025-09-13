#!/usr/bin/env python3
"""
Test new diart implementation
"""
import sys
import os

# Add project paths
sys.path.append(os.path.join(os.path.dirname(__file__), 'shared'))
sys.path.append(os.path.join(os.path.dirname(__file__), 'diart_process'))

def test_diart_imports():
    """Test if we can import diart components"""
    try:
        from diart import SpeakerDiarization, SpeakerDiarizationConfig
        from diart.sources import MicrophoneAudioSource
        import diart.operators as dops
        print("✅ All diart imports successful")
        return True
    except Exception as e:
        print(f"❌ Diart import failed: {e}")
        return False

def test_torch_imports():
    """Test if we can import torch"""
    try:
        import torch
        import torchaudio
        print("✅ Torch imports successful")
        return True
    except Exception as e:
        print(f"❌ Torch import failed: {e}")
        return False

def test_diart_config():
    """Test diart configuration"""
    try:
        from diart import SpeakerDiarizationConfig
        config = SpeakerDiarizationConfig(
            duration=5,
            step=0.5,
            latency="min",
            tau_active=0.5,
            rho_update=0.1,
            delta_new=0.57,
            sample_rate=16000
        )
        print("✅ Diart config creation successful")
        return True
    except Exception as e:
        print(f"❌ Diart config failed: {e}")
        return False

def test_communication():
    """Test communication module"""
    try:
        from communication import CommunicationManager, MessageType
        comm = CommunicationManager()
        print("✅ Communication module works")
        return True
    except Exception as e:
        print(f"❌ Communication failed: {e}")
        return False

def main():
    print("🧪 Testing New DIART Implementation")
    print("=" * 40)
    
    tests = [
        ("DIART Imports", test_diart_imports),
        ("Torch Imports", test_torch_imports),
        ("DIART Config", test_diart_config),
        ("Communication", test_communication)
    ]
    
    passed = 0
    for name, test_func in tests:
        print(f"\n🔍 Testing {name}...")
        if test_func():
            passed += 1
    
    print(f"\n📊 Results: {passed}/{len(tests)} tests passed")
    
    if passed == len(tests):
        print("🎉 New DIART implementation ready!")
    else:
        print("⚠️  Some components need fixing")

if __name__ == "__main__":
    main()