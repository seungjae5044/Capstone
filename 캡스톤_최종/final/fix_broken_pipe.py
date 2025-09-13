#!/usr/bin/env python3
"""
BrokenPipeError 방지 유틸리티
모든 Python 프로그램의 시작 부분에 추가할 코드
"""

import signal
import sys
import os

def fix_broken_pipe():
    """Fix BrokenPipeError by ignoring SIGPIPE"""
    try:
        # Unix-like systems only
        if hasattr(signal, 'SIGPIPE'):
            signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    except:
        pass

def setup_signal_handlers():
    """Setup proper signal handlers"""
    def signal_handler(signum, frame):
        """Clean exit on signals"""
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except:
            pass
        finally:
            os._exit(0)
    
    # Register signal handlers
    for sig in [signal.SIGINT, signal.SIGTERM]:
        try:
            signal.signal(sig, signal_handler)
        except:
            pass

def init_safe_io():
    """Initialize safe IO handling"""
    fix_broken_pipe()
    setup_signal_handlers()
    
    # Wrap stdout/stderr to handle broken pipe
    class SafeWriter:
        def __init__(self, stream):
            self.stream = stream
        
        def write(self, data):
            try:
                return self.stream.write(data)
            except BrokenPipeError:
                # Ignore broken pipe errors
                pass
            except Exception:
                pass
        
        def flush(self):
            try:
                return self.stream.flush()
            except BrokenPipeError:
                pass
            except Exception:
                pass
        
        def __getattr__(self, name):
            return getattr(self.stream, name)
    
    # Only wrap if not already wrapped
    if not hasattr(sys.stdout, '_safe_wrapped'):
        sys.stdout = SafeWriter(sys.stdout)
        sys.stdout._safe_wrapped = True
        
    if not hasattr(sys.stderr, '_safe_wrapped'):
        sys.stderr = SafeWriter(sys.stderr)
        sys.stderr._safe_wrapped = True

# Auto-initialize when imported
init_safe_io()