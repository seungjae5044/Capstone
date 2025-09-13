#!/usr/bin/env python3
"""
Memory optimization utilities for diart speaker diarization
Provides tools to monitor and optimize memory usage during processing
"""
import gc
import psutil
import torch
import numpy as np
from typing import Dict, Any, Optional
import threading
import time
import logging

class MemoryOptimizer:
    """Memory optimization and monitoring utilities"""
    
    def __init__(self, log_interval: int = 30):
        self.process = psutil.Process()
        self.log_interval = log_interval
        self.initial_memory = self.get_memory_usage()
        self.peak_memory = self.initial_memory
        self.monitoring = False
        self.monitor_thread = None
        
        # Setup logging
        self.logger = logging.getLogger(__name__)
        
    def get_memory_usage(self) -> Dict[str, float]:
        """Get current memory usage in MB"""
        memory_info = self.process.memory_info()
        
        result = {
            'rss': memory_info.rss / 1024 / 1024,  # Resident Set Size
            'vms': memory_info.vms / 1024 / 1024,  # Virtual Memory Size
        }
        
        # Add GPU memory if available
        if torch.cuda.is_available():
            result['gpu_allocated'] = torch.cuda.memory_allocated() / 1024 / 1024
            result['gpu_reserved'] = torch.cuda.memory_reserved() / 1024 / 1024
        
        return result
    
    def optimize_memory(self, aggressive: bool = False):
        """Perform memory optimization"""
        # Standard cleanup
        gc.collect()
        
        # GPU cleanup if available
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if aggressive:
                torch.cuda.synchronize()
        
        # Aggressive cleanup
        if aggressive:
            # Force multiple GC cycles
            for _ in range(3):
                gc.collect()
        
        current_memory = self.get_memory_usage()
        self.logger.debug(f"Memory after optimization: {current_memory}")
        
        return current_memory
    
    def start_monitoring(self):
        """Start background memory monitoring"""
        if self.monitoring:
            return
        
        self.monitoring = True
        self.monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.monitor_thread.start()
        self.logger.info("Memory monitoring started")
    
    def stop_monitoring(self):
        """Stop background memory monitoring"""
        self.monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=1)
        self.logger.info("Memory monitoring stopped")
    
    def _monitor_loop(self):
        """Background monitoring loop"""
        while self.monitoring:
            try:
                memory = self.get_memory_usage()
                
                # Update peak memory
                if memory['rss'] > self.peak_memory['rss']:
                    self.peak_memory = memory.copy()
                
                # Log memory usage
                self.logger.info(f"Memory usage: RSS={memory['rss']:.1f}MB")
                
                # Auto-optimize if memory is high
                if memory['rss'] > 1000:  # 1GB threshold
                    self.logger.warning("High memory usage detected, optimizing...")
                    self.optimize_memory()
                
                time.sleep(self.log_interval)
                
            except Exception as e:
                self.logger.error(f"Memory monitoring error: {e}")
                break
    
    def get_summary(self) -> Dict[str, Any]:
        """Get memory usage summary"""
        current = self.get_memory_usage()
        
        return {
            'initial_memory_mb': self.initial_memory,
            'current_memory_mb': current,
            'peak_memory_mb': self.peak_memory,
            'memory_growth_mb': current['rss'] - self.initial_memory['rss'],
        }
    
    def print_summary(self):
        """Print memory usage summary"""
        summary = self.get_summary()
        
        print("\\n📊 Memory Usage Summary:")
        print(f"   Initial: {summary['initial_memory_mb']['rss']:.1f} MB")
        print(f"   Current: {summary['current_memory_mb']['rss']:.1f} MB")
        print(f"   Peak: {summary['peak_memory_mb']['rss']:.1f} MB")
        print(f"   Growth: {summary['memory_growth_mb']:.1f} MB")
        
        if 'gpu_allocated' in summary['current_memory_mb']:
            gpu_current = summary['current_memory_mb']['gpu_allocated']
            gpu_peak = summary['peak_memory_mb'].get('gpu_allocated', 0)
            print(f"   GPU Current: {gpu_current:.1f} MB")
            print(f"   GPU Peak: {gpu_peak:.1f} MB")

class AudioBufferOptimizer:
    """Optimized audio buffer management"""
    
    def __init__(self, max_buffer_size: int = 1000):
        self.max_buffer_size = max_buffer_size
        self.buffers = {}
        
    def get_optimized_buffer(self, shape: tuple, dtype=np.float32) -> np.ndarray:
        """Get or create optimized buffer"""
        key = (shape, dtype)
        
        if key not in self.buffers:
            # Pre-allocate buffer
            self.buffers[key] = np.empty(shape, dtype=dtype)
        
        return self.buffers[key]
    
    def clear_buffers(self):
        """Clear all buffers"""
        self.buffers.clear()
        gc.collect()

class TranscriptionCache:
    """LRU cache for transcriptions to avoid reprocessing"""
    
    def __init__(self, max_size: int = 100):
        self.max_size = max_size
        self.cache = {}
        self.access_order = []
    
    def get(self, audio_hash: str) -> Optional[Dict]:
        """Get cached transcription"""
        if audio_hash in self.cache:
            # Move to end (most recently used)
            self.access_order.remove(audio_hash)
            self.access_order.append(audio_hash)
            return self.cache[audio_hash]
        return None
    
    def put(self, audio_hash: str, transcription: Dict):
        """Cache transcription"""
        if audio_hash in self.cache:
            # Update existing
            self.cache[audio_hash] = transcription
            self.access_order.remove(audio_hash)
            self.access_order.append(audio_hash)
        else:
            # Add new
            if len(self.cache) >= self.max_size:
                # Remove least recently used
                oldest = self.access_order.pop(0)
                del self.cache[oldest]
            
            self.cache[audio_hash] = transcription
            self.access_order.append(audio_hash)
    
    def clear(self):
        """Clear cache"""
        self.cache.clear()
        self.access_order.clear()
        gc.collect()

def optimize_torch_settings():
    """Optimize PyTorch settings for memory efficiency"""
    if torch.cuda.is_available():
        # Enable memory-efficient attention if available
        torch.backends.cuda.enable_flash_sdp(True)
        
        # Set memory growth
        torch.cuda.empty_cache()
        
        # Optimize CUDA settings
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.enabled = True
    
    # CPU optimizations
    torch.set_num_threads(min(4, torch.get_num_threads()))

def create_memory_efficient_config(base_config: Dict) -> Dict:
    """Create memory-efficient configuration"""
    config = base_config.copy()
    
    # Reduce batch sizes
    if 'batch_size' in config:
        config['batch_size'] = max(1, config['batch_size'] // 2)
    
    # Optimize duration and step
    if 'duration' in config:
        config['duration'] = min(4, config['duration'])
    
    if 'step' in config:
        config['step'] = max(0.5, config['step'])
    
    return config

# Context manager for automatic memory optimization
class MemoryOptimizedContext:
    """Context manager for memory optimization"""
    
    def __init__(self, auto_optimize: bool = True, monitor: bool = False):
        self.auto_optimize = auto_optimize
        self.monitor = monitor
        self.optimizer = None
    
    def __enter__(self):
        if self.monitor:
            self.optimizer = MemoryOptimizer()
            self.optimizer.start_monitoring()
        
        # Initial optimization
        if self.auto_optimize:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        return self.optimizer
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.optimizer:
            self.optimizer.stop_monitoring()
            self.optimizer.print_summary()
        
        # Final cleanup
        if self.auto_optimize:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()