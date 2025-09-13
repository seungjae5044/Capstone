"""
File-based inter-process communication for independent processes
"""
import json
import os
import time
import tempfile
import fcntl
from typing import Dict, Any, Optional
from dataclasses import dataclass, asdict
from enum import Enum
import threading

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

class FileCommunicationManager:
    def __init__(self, base_dir: str = None):
        if base_dir is None:
            self.base_dir = os.path.join(tempfile.gettempdir(), "meeting_eval_comm")
        else:
            self.base_dir = base_dir
            
        os.makedirs(self.base_dir, exist_ok=True)
        
        # Define communication channels
        self.channels = {
            'diart_to_llm': 'diart_to_llm.json',
            'llm_to_interface': 'llm_to_interface.json',
            'interface_to_diart': 'interface_to_diart.json',
            'interface_to_llm': 'interface_to_llm.json'
        }
        
        # Initialize channel files
        for channel_file in self.channels.values():
            file_path = os.path.join(self.base_dir, channel_file)
            if not os.path.exists(file_path):
                with open(file_path, 'w') as f:
                    json.dump([], f)
    
    def send_message(self, channel: str, msg_type: MessageType, data: Dict[str, Any], sender: str):
        """Send a message through the specified channel"""
        if channel not in self.channels:
            raise ValueError(f"Unknown channel: {channel}")
        
        message = Message(
            type=msg_type,
            data=data,
            timestamp=time.time(),
            sender=sender
        )
        
        file_path = os.path.join(self.base_dir, self.channels[channel])
        
        # Write message to file with locking
        try:
            with open(file_path, 'r+') as f:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)
                try:
                    messages = json.load(f)
                except (json.JSONDecodeError, ValueError):
                    messages = []
                
                # Convert message to dict for JSON serialization
                message_dict = asdict(message)
                message_dict['type'] = message_dict['type'].value  # Convert enum to string
                
                messages.append(message_dict)
                
                # Keep only last 100 messages to prevent file bloat
                if len(messages) > 100:
                    messages = messages[-100:]
                
                f.seek(0)
                f.truncate()
                json.dump(messages, f, indent=2)
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
                
        except Exception as e:
            print(f"Error sending message to {channel}: {e}")
    
    def receive_message(self, channel: str, timeout: Optional[float] = None) -> Optional[Message]:
        """Receive a message from the specified channel"""
        if channel not in self.channels:
            raise ValueError(f"Unknown channel: {channel}")
        
        file_path = os.path.join(self.base_dir, self.channels[channel])
        
        start_time = time.time()
        
        while True:
            try:
                with open(file_path, 'r') as f:
                    fcntl.flock(f.fileno(), fcntl.LOCK_SH)
                    try:
                        messages = json.load(f)
                    except (json.JSONDecodeError, ValueError):
                        messages = []
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)
                
                if messages:
                    # Get the latest unread message
                    latest_message = messages[-1]
                    
                    # Remove the message after reading
                    with open(file_path, 'w') as f:
                        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
                        json.dump(messages[:-1], f, indent=2)
                        fcntl.flock(f.fileno(), fcntl.LOCK_UN)
                    
                    # Convert back to Message object
                    message = Message(
                        type=MessageType(latest_message['type']),
                        data=latest_message['data'],
                        timestamp=latest_message['timestamp'],
                        sender=latest_message['sender']
                    )
                    return message
                
                # Check timeout
                if timeout is not None:
                    if time.time() - start_time > timeout:
                        return None
                
                time.sleep(0.1)  # Small delay to prevent busy waiting
                
            except Exception as e:
                print(f"Error receiving message from {channel}: {e}")
                if timeout is not None:
                    if time.time() - start_time > timeout:
                        return None
                time.sleep(0.1)
    
    def clear_channel(self, channel: str):
        """Clear all messages from a channel"""
        if channel not in self.channels:
            raise ValueError(f"Unknown channel: {channel}")
        
        file_path = os.path.join(self.base_dir, self.channels[channel])
        with open(file_path, 'w') as f:
            json.dump([], f)
    
    def get_channel_status(self):
        """Get status of all channels"""
        status = {}
        for channel, filename in self.channels.items():
            file_path = os.path.join(self.base_dir, filename)
            try:
                with open(file_path, 'r') as f:
                    messages = json.load(f)
                status[channel] = len(messages)
            except:
                status[channel] = 0
        return status