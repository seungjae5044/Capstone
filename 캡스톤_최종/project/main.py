"""
Main launcher for the real-time meeting evaluation system
"""
import subprocess
import sys
import os
import time
import signal
from typing import List
import threading

class ProcessManager:
    def __init__(self):
        self.processes = []
        self.conda_envs = {
            'diart': 'diart',
            'llm': 'llm', 
            'interface': 'interface'
        }
        
    def run_process(self, env_name: str, script_path: str, name: str):
        """Run a process in specified conda environment"""
        try:
            cmd = [
                'conda', 'run', '-n', self.conda_envs[env_name],
                'python', script_path
            ]
            
            print(f"Starting {name} process...")
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                universal_newlines=True
            )
            
            self.processes.append((process, name))
            
            # Monitor output
            def monitor_output(proc, proc_name):
                for line in iter(proc.stdout.readline, ''):
                    print(f"[{proc_name}] {line.strip()}")
                
                for line in iter(proc.stderr.readline, ''):
                    print(f"[{proc_name}] ERROR: {line.strip()}")
            
            # Start monitoring thread
            monitor_thread = threading.Thread(
                target=monitor_output, 
                args=(process, name),
                daemon=True
            )
            monitor_thread.start()
            
            return process
            
        except Exception as e:
            print(f"Error starting {name}: {e}")
            return None
    
    def start_all_processes(self):
        """Start all system processes"""
        print("🚀 Starting Real-time Meeting Evaluation System")
        print("=" * 50)
        
        # Start LLM process first
        llm_script = os.path.join('llm_process', 'llm_evaluator.py')
        self.run_process('llm', llm_script, 'LLM-Evaluator')
        time.sleep(2)
        
        # Start diart process
        diart_script = os.path.join('diart_process', 'diart_processor.py')
        self.run_process('diart', diart_script, 'DIART-Processor')
        time.sleep(2)
        
        # Start interface process
        interface_script = os.path.join('interface_process', 'app.py')
        self.run_process('interface', interface_script, 'Web-Interface')
        time.sleep(3)
        
        print("\n✅ All processes started!")
        print("🌐 Web interface available at: http://localhost:8001")
        print("\n📝 Instructions:")
        print("1. Open http://localhost:8001 in your browser")
        print("2. Enter meeting topic and participants")
        print("3. Click 'Start Meeting' to begin")
        print("4. Speak into your microphone")
        print("5. Watch real-time transcription and scores")
        print("6. Click 'End Meeting' to generate report")
        print("\n⏹️  Press Ctrl+C to stop all processes")
        
    def stop_all_processes(self):
        """Stop all running processes"""
        print("\n🛑 Stopping all processes...")
        
        for process, name in self.processes:
            try:
                process.terminate()
                process.wait(timeout=5)
                print(f"✅ Stopped {name}")
            except subprocess.TimeoutExpired:
                process.kill()
                print(f"🔴 Force killed {name}")
            except Exception as e:
                print(f"❌ Error stopping {name}: {e}")
        
        self.processes.clear()
        print("🏁 All processes stopped")

def check_dependencies():
    """Check if required conda environments exist"""
    try:
        result = subprocess.run(['conda', 'env', 'list'], 
                              capture_output=True, text=True)
        
        required_envs = ['diart', 'llm', 'interface']
        available_envs = result.stdout
        
        missing_envs = []
        for env in required_envs:
            if env not in available_envs:
                missing_envs.append(env)
        
        if missing_envs:
            print(f"❌ Missing conda environments: {missing_envs}")
            print("Please create the required environments first:")
            for env in missing_envs:
                print(f"  conda create -n {env} python=3.9")
            return False
        
        print("✅ All required conda environments found")
        return True
        
    except Exception as e:
        print(f"❌ Error checking dependencies: {e}")
        return False

def install_interface_dependencies():
    """Install dependencies for interface environment"""
    try:
        print("📦 Installing interface dependencies...")
        subprocess.run([
            'conda', 'run', '-n', 'interface',
            'pip', 'install', '-r', 'interface_process/requirements.txt'
        ], check=True)
        
        # Also install reportlab for PDF generation
        subprocess.run([
            'conda', 'run', '-n', 'interface',
            'pip', 'install', 'reportlab'
        ], check=True)
        
        print("✅ Interface dependencies installed")
        return True
        
    except Exception as e:
        print(f"❌ Error installing dependencies: {e}")
        return False

def main():
    print("🎤 Real-time Meeting Evaluation System")
    print("=====================================")
    
    # Check dependencies
    if not check_dependencies():
        sys.exit(1)
    
    # Install interface dependencies
    if not install_interface_dependencies():
        print("⚠️  Warning: Could not install interface dependencies")
        print("Please run manually:")
        print("conda activate interface")
        print("pip install -r interface_process/requirements.txt")
        print("pip install reportlab")
    
    # Change to project directory
    project_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(project_dir)
    
    manager = ProcessManager()
    
    def signal_handler(signum, frame):
        manager.stop_all_processes()
        sys.exit(0)
    
    # Register signal handler for graceful shutdown
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    try:
        manager.start_all_processes()
        
        # Keep main process alive
        while True:
            time.sleep(1)
            
            # Check if all processes are still running
            active_processes = 0
            for process, name in manager.processes:
                if process.poll() is None:
                    active_processes += 1
                else:
                    print(f"⚠️  Process {name} has stopped")
            
            if active_processes == 0:
                print("❌ All processes have stopped")
                break
                
    except KeyboardInterrupt:
        pass
    finally:
        manager.stop_all_processes()

if __name__ == "__main__":
    main()