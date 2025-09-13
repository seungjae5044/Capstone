#!/usr/bin/env python3
"""
🎤 Enhanced Microphone Utilities
- 강력한 에러 처리 및 복구
- 마이크 권한 자동 확인
- 여러 설정으로 자동 재시도
- 상세한 진단 정보 제공
"""

import sounddevice as sd
import numpy as np
import time
import threading
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn

@dataclass
class MicrophoneDevice:
    """Microphone device information"""
    id: int
    name: str
    channels: int
    samplerate: float
    hostapi: int
    hostapi_name: str
    is_default: bool = False

class EnhancedMicrophoneManager:
    """Enhanced microphone management with robust error handling"""
    
    def __init__(self):
        self.console = Console()
        self.tested_devices = {}
        self.working_configs = []
    
    def scan_microphones(self) -> List[MicrophoneDevice]:
        """Scan and return all available microphone devices"""
        try:
            devices = sd.query_devices()
            hostapis = sd.query_hostapis()
            default_input = sd.default.device[0] if sd.default.device else None
            
            microphones = []
            
            for i, device in enumerate(devices):
                if device['max_input_channels'] > 0:
                    hostapi_info = hostapis[device['hostapi']]
                    
                    mic = MicrophoneDevice(
                        id=i,
                        name=device['name'],
                        channels=device['max_input_channels'],
                        samplerate=device['default_samplerate'],
                        hostapi=device['hostapi'],
                        hostapi_name=hostapi_info['name'],
                        is_default=(i == default_input)
                    )
                    microphones.append(mic)
            
            return microphones
            
        except Exception as e:
            self.console.print(f"[red]❌ 마이크 스캔 실패: {e}[/red]")
            return []
    
    def display_microphones(self, microphones: List[MicrophoneDevice]):
        """Display microphones in a beautiful table"""
        if not microphones:
            self.console.print("[red]❌ 사용 가능한 마이크가 없습니다.[/red]")
            return
        
        table = Table(title="🎤 사용 가능한 마이크 장치", show_header=True, header_style="bold magenta")
        table.add_column("ID", style="dim", width=6)
        table.add_column("장치명", style="cyan", min_width=20)
        table.add_column("채널", justify="right", width=8)
        table.add_column("샘플레이트", justify="right", width=12)
        table.add_column("API", style="blue", width=15)
        table.add_column("상태", width=10)
        
        for mic in microphones:
            status = "🟢 기본" if mic.is_default else "⚪ 사용가능"
            
            table.add_row(
                str(mic.id),
                mic.name,
                str(mic.channels),
                f"{mic.samplerate:.0f}Hz",
                mic.hostapi_name,
                status
            )
        
        self.console.print(table)
    
    def test_microphone_config(self, device_id: int, samplerate: int = 16000, 
                             channels: int = 1, duration: float = 2.0) -> Tuple[bool, Dict]:
        """Test a specific microphone configuration"""
        config = {
            'device_id': device_id,
            'samplerate': samplerate,
            'channels': channels,
            'duration': duration
        }
        
        try:
            # Record test audio
            recording = sd.rec(
                int(duration * samplerate), 
                samplerate=samplerate, 
                channels=channels,
                device=device_id,
                dtype=np.float32
            )
            sd.wait()
            
            # Analyze recording
            if recording.ndim > 1:
                audio_data = recording.mean(axis=1)
            else:
                audio_data = recording
            
            rms = np.sqrt(np.mean(audio_data ** 2))
            max_amplitude = np.max(np.abs(audio_data))
            
            # Check if we got meaningful audio
            success = rms > 0.001 and max_amplitude > 0.001
            
            result = {
                'success': success,
                'rms': rms,
                'max_amplitude': max_amplitude,
                'config': config,
                'recording_length': len(audio_data),
                'error': None
            }
            
            return success, result
            
        except Exception as e:
            result = {
                'success': False,
                'error': str(e),
                'config': config
            }
            return False, result
    
    def find_working_microphone(self, microphones: List[MicrophoneDevice]) -> Optional[MicrophoneDevice]:
        """Find the first working microphone with extensive testing"""
        self.console.print("\n[yellow]🔍 최적의 마이크 설정을 찾는 중...[/yellow]")
        
        # Test configurations to try
        test_configs = [
            {'samplerate': 16000, 'channels': 1},
            {'samplerate': 44100, 'channels': 1},
            {'samplerate': 48000, 'channels': 1},
            {'samplerate': 22050, 'channels': 1},
        ]
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=self.console
        ) as progress:
            
            for mic in microphones:
                task = progress.add_task(f"테스트 중: {mic.name[:30]}...", total=len(test_configs))
                
                for config in test_configs:
                    try:
                        progress.update(task, description=f"테스트: {mic.name[:20]} ({config['samplerate']}Hz)")
                        
                        success, result = self.test_microphone_config(
                            mic.id, 
                            config['samplerate'], 
                            config['channels']
                        )
                        
                        if success:
                            self.working_configs.append((mic, config, result))
                            progress.update(task, completed=len(test_configs))
                            self.console.print(f"[green]✅ 작동하는 설정 발견: {mic.name}[/green]")
                            return mic
                        
                        progress.advance(task)
                        
                    except Exception as e:
                        progress.advance(task)
                        continue
                
                progress.update(task, completed=len(test_configs))
        
        return None
    
    def auto_select_microphone(self) -> Optional[MicrophoneDevice]:
        """Automatically select the best working microphone"""
        self.console.print("[bold blue]🎤 마이크 자동 선택 시작[/bold blue]")
        
        # Scan microphones
        microphones = self.scan_microphones()
        if not microphones:
            return None
        
        self.display_microphones(microphones)
        
        # Try default device first
        default_mics = [mic for mic in microphones if mic.is_default]
        if default_mics:
            self.console.print(f"\n[cyan]🎯 기본 마이크 테스트: {default_mics[0].name}[/cyan]")
            working_mic = self.find_working_microphone([default_mics[0]])
            if working_mic:
                return working_mic
        
        # Try all devices
        self.console.print(f"\n[cyan]🔍 모든 마이크 장치 테스트 중...[/cyan]")
        working_mic = self.find_working_microphone(microphones)
        
        return working_mic
    
    def test_microphone_detailed(self, device: MicrophoneDevice, duration: float = 3.0) -> bool:
        """Perform detailed microphone test with user feedback"""
        self.console.print(f"\n[bold green]🎤 상세 마이크 테스트[/bold green]")
        self.console.print(f"장치: [cyan]{device.name}[/cyan]")
        self.console.print(f"설정: {16000}Hz, 1채널")
        self.console.print(f"테스트 시간: {duration}초")
        self.console.print("\n[yellow]💬 아무 말이나 해보세요![/yellow]")
        
        try:
            # Start recording with countdown
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                console=self.console
            ) as progress:
                task = progress.add_task("녹음 중...", total=int(duration * 10))
                
                recording = sd.rec(
                    int(duration * 16000), 
                    samplerate=16000, 
                    channels=1,
                    device=device.id,
                    dtype=np.float32
                )
                
                # Update progress during recording
                for i in range(int(duration * 10)):
                    time.sleep(0.1)
                    progress.advance(task)
                
                sd.wait()
            
            # Analyze results
            if recording.ndim > 1:
                audio_data = recording.mean(axis=1)
            else:
                audio_data = recording
            
            rms = np.sqrt(np.mean(audio_data ** 2))
            max_amplitude = np.max(np.abs(audio_data))
            
            # Display results
            results_table = Table(title="📊 테스트 결과", show_header=True)
            results_table.add_column("항목", style="cyan")
            results_table.add_column("값", style="green")
            results_table.add_column("평가", style="yellow")
            
            # RMS analysis
            rms_status = "🟢 좋음" if rms > 0.01 else "🟡 보통" if rms > 0.001 else "🔴 낮음"
            results_table.add_row("RMS 레벨", f"{rms:.6f}", rms_status)
            
            # Max amplitude analysis
            max_status = "🟢 좋음" if max_amplitude > 0.1 else "🟡 보통" if max_amplitude > 0.01 else "🔴 낮음"
            results_table.add_row("최대 진폭", f"{max_amplitude:.6f}", max_status)
            
            # Overall assessment
            overall = "✅ 정상" if rms > 0.001 and max_amplitude > 0.01 else "⚠️ 주의"
            results_table.add_row("전체 평가", overall, "")
            
            self.console.print(results_table)
            
            if rms > 0.001:
                self.console.print("[green]✅ 마이크가 정상적으로 작동합니다![/green]")
                return True
            else:
                self.console.print("[red]❌ 마이크 입력이 감지되지 않습니다.[/red]")
                self.console.print("[yellow]💡 마이크 볼륨이나 권한을 확인해주세요.[/yellow]")
                return False
                
        except Exception as e:
            self.console.print(f"[red]❌ 마이크 테스트 실패: {e}[/red]")
            return False
    
    def get_optimal_config(self, device: MicrophoneDevice) -> Dict:
        """Get optimal configuration for a device"""
        # Check if we have tested this device
        for mic, config, result in self.working_configs:
            if mic.id == device.id:
                return {
                    'device_id': device.id,
                    'samplerate': config['samplerate'],
                    'channels': config['channels'],
                    'performance': result
                }
        
        # Return default config
        return {
            'device_id': device.id,
            'samplerate': 16000,
            'channels': 1,
            'performance': None
        }

# Convenience functions for backward compatibility
def list_microphones() -> List[Dict]:
    """List microphones in old format for compatibility"""
    manager = EnhancedMicrophoneManager()
    mics = manager.scan_microphones()
    
    return [
        {
            'id': mic.id,
            'name': mic.name,
            'channels': mic.channels,
            'samplerate': mic.samplerate
        }
        for mic in mics
    ]

def select_microphone() -> Optional[Dict]:
    """Auto-select microphone in old format for compatibility"""
    manager = EnhancedMicrophoneManager()
    mic = manager.auto_select_microphone()
    
    if mic:
        return {
            'id': mic.id,
            'name': mic.name,
            'channels': mic.channels,
            'samplerate': mic.samplerate
        }
    return None

def test_microphone(device_info: Optional[Dict] = None, duration: float = 3.0) -> bool:
    """Test microphone in old format for compatibility"""
    manager = EnhancedMicrophoneManager()
    
    if device_info:
        mic = MicrophoneDevice(
            id=device_info['id'],
            name=device_info['name'],
            channels=device_info['channels'],
            samplerate=device_info['samplerate'],
            hostapi=0,
            hostapi_name="Unknown"
        )
        return manager.test_microphone_detailed(mic, duration)
    else:
        # Test default device
        mics = manager.scan_microphones()
        if mics:
            return manager.test_microphone_detailed(mics[0], duration)
        return False

def main():
    """Demo function"""
    manager = EnhancedMicrophoneManager()
    
    console = Console()
    console.print("[bold blue]🎤 Enhanced Microphone Utilities Demo[/bold blue]")
    
    # Auto-select and test microphone
    mic = manager.auto_select_microphone()
    
    if mic:
        console.print(f"\n[green]✅ 선택된 마이크: {mic.name}[/green]")
        
        # Detailed test
        success = manager.test_microphone_detailed(mic)
        
        if success:
            config = manager.get_optimal_config(mic)
            console.print(f"\n[cyan]🔧 최적 설정:[/cyan]")
            console.print(f"   장치 ID: {config['device_id']}")
            console.print(f"   샘플레이트: {config['samplerate']}Hz")
            console.print(f"   채널: {config['channels']}")
    else:
        console.print("[red]❌ 작동하는 마이크를 찾을 수 없습니다.[/red]")

if __name__ == "__main__":
    main()