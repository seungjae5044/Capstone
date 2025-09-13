"""
Inter-process communication utilities using multiprocessing queues and shared memory
"""
import multiprocessing as mp
mp.set_start_method('fork', force=True)
import json
import time
from typing import Dict, Any, Optional
from dataclasses import dataclass
from enum import Enum

class MessageType(Enum):
    TRANSCRIPTION = "transcription"
    EVALUATION = "evaluation"
    SCORES = "scores"
    MEETING_START = "meeting_start"
    MEETING_END = "meeting_end"
    ERROR = "error"

@dataclass
class Message:
    type: MessageType
    data: Dict[str, Any]
    timestamp: float
    sender: str

class CommunicationManager:
    def __init__(self):
        self.queues = {
            'diart_to_llm': mp.Queue(),
            'llm_to_interface': mp.Queue(),
            'interface_to_diart': mp.Queue(),
            'interface_to_llm': mp.Queue()
        }
        
        # Shared data for meeting state
        self.manager = mp.Manager()
        self.shared_data = self.manager.dict({
            'meeting_active': False,
            'meeting_topic': '',
            'participants': [],
            'total_sentences': 0,
            'participant_scores': {}
        })
    
    def send_message(self, queue_name: str, msg_type: MessageType, data: Dict[str, Any], sender: str):
        """Send a message through the specified queue"""
        message = Message(
            type=msg_type,
            data=data,
            timestamp=time.time(),
            sender=sender
        )
        
        if queue_name in self.queues:
            self.queues[queue_name].put(message)
        else:
            raise ValueError(f"Unknown queue: {queue_name}")
    
    def receive_message(self, queue_name: str, timeout: Optional[float] = None) -> Optional[Message]:
        """Receive a message from the specified queue"""
        if queue_name not in self.queues:
            raise ValueError(f"Unknown queue: {queue_name}")
        
        try:
            if timeout is None:
                return self.queues[queue_name].get_nowait()
            else:
                return self.queues[queue_name].get(timeout=timeout)
        except:
            return None
    
    def update_shared_data(self, key: str, value: Any):
        """Update shared data"""
        self.shared_data[key] = value
    
    def get_shared_data(self, key: str = None):
        """Get shared data"""
        if key is None:
            return dict(self.shared_data)
        return self.shared_data.get(key)