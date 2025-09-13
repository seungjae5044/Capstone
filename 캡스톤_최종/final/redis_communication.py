import redis
import json
import time
from dataclasses import dataclass, asdict
from typing import Dict, Any, Optional
from enum import Enum
import threading
from redis.connection import ConnectionPool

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
    def __init__(self, host='localhost', port=6379, db=0, max_connections=10):
        # Use connection pooling for better performance
        self.pool = ConnectionPool(host=host, port=port, db=db, 
                                 max_connections=max_connections, decode_responses=True)
        self.redis_client = redis.Redis(connection_pool=self.pool)
        self._lock = threading.RLock()
        
        # 큐 이름 정의
        self.queues = {
            "transcription": "transcription_queue",
            "evaluation": "evaluation_queue", 
            "control": "control_queue"
        }
        
    def send_message(self, queue: str, msg_type: MessageType, data: Dict[str, Any], sender: str):
        """메시지를 Redis 큐에 전송 (최적화된 버전)"""
        try:
            with self._lock:
                message = Message(type=msg_type, data=data, timestamp=time.time(), sender=sender)
                message_dict = asdict(message)
                message_dict['type'] = message_dict['type'].value
                
                queue_name = self.queues.get(queue, queue)
                # Use pipeline for better performance
                pipe = self.redis_client.pipeline()
                pipe.rpush(queue_name, json.dumps(message_dict, separators=(',', ':')))
                pipe.execute()
        except Exception as e:
            print(f"Redis send error: {e}")
        
    def receive_message(self, queue: str, timeout: int = 1) -> Optional[Message]:
        """Redis 큐에서 메시지 수신 (최적화된 블로킹)"""
        try:
            queue_name = self.queues.get(queue, queue)
            result = self.redis_client.blpop(queue_name, timeout=timeout)
            
            if result:
                _, message_json = result
                message_dict = json.loads(message_json)
                message_dict['type'] = MessageType(message_dict['type'])
                return Message(**message_dict)
        except Exception as e:
            print(f"Redis receive error: {e}")
        return None
        
    def check_messages(self, queue: str, max_messages: int = 100) -> list:
        """큐의 메시지들을 배치로 확인 (논블로킹, 메모리 최적화)"""
        try:
            queue_name = self.queues.get(queue, queue)
            messages = []
            
            # Use pipeline for batch operations
            pipe = self.redis_client.pipeline()
            for _ in range(min(max_messages, 50)):  # Limit batch size
                pipe.lpop(queue_name)
            
            results = pipe.execute()
            
            for message_json in results:
                if message_json:
                    try:
                        message_dict = json.loads(message_json)
                        message_dict['type'] = MessageType(message_dict['type'])
                        messages.append(Message(**message_dict))
                    except (json.JSONDecodeError, KeyError, ValueError):
                        continue  # Skip invalid messages
                else:
                    break  # No more messages
            
            return messages
        except Exception as e:
            print(f"Redis batch check error: {e}")
            return []
        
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
        except Exception:
            return False
    
    def close(self):
        """연결 정리"""
        try:
            self.redis_client.close()
            self.pool.disconnect()
        except Exception:
            pass
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()