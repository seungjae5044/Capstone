import redis
import json
import time
from dataclasses import dataclass, asdict
from typing import Dict, Any, Optional
from enum import Enum

class MessageType(Enum):
    START = "start"
    STOP = "stop" 
    AUDIO_DATA = "audio_data"
    TRANSCRIPTION = "transcription"
    EVALUATION = "evaluation"
    STATUS = "status"

@dataclass
class Message:
    type: MessageType
    data: Dict[str, Any]
    timestamp: float
    sender: str

class RedisCommunicationManager:
    def __init__(self, host='localhost', port=6379, db=0):
        self.redis_client = redis.Redis(host=host, port=port, db=db, decode_responses=True)
        
        # 큐 이름 정의
        self.queues = {
            "transcription": "transcription_queue",
            "evaluation": "evaluation_queue", 
            "control": "control_queue"
        }
        
    def send_message(self, queue: str, msg_type: MessageType, data: Dict[str, Any], sender: str):
        """메시지를 Redis 큐에 전송"""
        message = Message(type=msg_type, data=data, timestamp=time.time(), sender=sender)
        message_dict = asdict(message)
        message_dict['type'] = message_dict['type'].value
        
        queue_name = self.queues.get(queue, queue)
        self.redis_client.rpush(queue_name, json.dumps(message_dict))
        
    def receive_message(self, queue: str, timeout: int = 1) -> Optional[Message]:
        """Redis 큐에서 메시지 수신 (블로킹)"""
        queue_name = self.queues.get(queue, queue)
        result = self.redis_client.blpop(queue_name, timeout=timeout)
        
        if result:
            _, message_json = result
            message_dict = json.loads(message_json)
            message_dict['type'] = MessageType(message_dict['type'])
            return Message(**message_dict)
        return None
        
    def check_messages(self, queue: str) -> list:
        """큐의 모든 메시지 확인 (논블로킹)"""
        queue_name = self.queues.get(queue, queue)
        messages = []
        
        while True:
            message_json = self.redis_client.lpop(queue_name)
            if not message_json:
                break
                
            message_dict = json.loads(message_json)
            message_dict['type'] = MessageType(message_dict['type'])
            messages.append(Message(**message_dict))
            
        return messages
        
    def clear_queue(self, queue: str):
        """큐 비우기"""
        queue_name = self.queues.get(queue, queue)
        self.redis_client.delete(queue_name)
        
    def get_queue_length(self, queue: str) -> int:
        """큐 길이 확인"""
        queue_name = self.queues.get(queue, queue)
        return self.redis_client.llen(queue_name)
        
    def ping(self) -> bool:
        """Redis 연결 확인"""
        try:
            return self.redis_client.ping()
        except:
            return False