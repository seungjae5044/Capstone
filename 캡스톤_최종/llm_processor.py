import os
import sys
import time
from dataclasses import dataclass
from typing import Dict, List

sys.path.append(os.path.join(os.path.dirname(__file__), 'diart'))

from final_final.meeting_evaluator import MeetingEvaluator
from redis_communication import RedisCommunicationManager, MessageType

@dataclass
class MeetingContext:
    topic: str = "회의 주제가 설정되지 않았습니다"
    statements: List[str] = None
    
    def __post_init__(self):
        if self.statements is None:
            self.statements = []

class LLMProcessor:
    def __init__(self):
        print("Initializing LLM Processor...")
        self.evaluator = MeetingEvaluator()
        self.redis_manager = RedisCommunicationManager()
        self.meeting_context = MeetingContext()
        self.running = False
        
    def start_processing(self):
        """Start processing STT messages from Redis"""
        self.running = True
        print("LLM Processor started. Waiting for messages...")
        
        # Check Redis connection
        if not self.redis_manager.ping():
            print("ERROR: Cannot connect to Redis server!")
            return
            
        while self.running:
            try:
                # Receive transcription messages
                message = self.redis_manager.receive_message("transcription", timeout=1)
                
                if message:
                    self.process_message(message)
                    
            except KeyboardInterrupt:
                print("\nShutting down LLM Processor...")
                break
            except Exception as e:
                print(f"Error processing message: {e}")
                time.sleep(1)
                
        self.cleanup()
    
    def process_message(self, message):
        """Process incoming message based on type"""
        try:
            if message.type == MessageType.TRANSCRIPTION:
                self.handle_transcription(message)
            elif message.type == MessageType.START:
                self.handle_meeting_start(message)
            elif message.type == MessageType.STOP:
                self.handle_meeting_end(message)
            else:
                print(f"Unknown message type: {message.type}")
                
        except Exception as e:
            print(f"Error handling message: {e}")
    
    def handle_transcription(self, message):
        """Handle STT transcription message"""
        data = message.data
        speaker_id = data.get('speaker_id', 'Unknown')
        text = data.get('text', '')
        
        if not text.strip():
            return
            
        print(f"\n[STT] {speaker_id}: {text}")
        
        # Evaluate the statement
        evaluation = self.evaluator.evaluate_statement(
            meeting_topic=self.meeting_context.topic,
            previous_statements=self.meeting_context.statements,
            current_statement=text,
            user_id=speaker_id
        )
        
        # Add to context
        self.meeting_context.statements.append(text)
        
        # Keep only last 20 statements for memory efficiency
        if len(self.meeting_context.statements) > 20:
            self.meeting_context.statements = self.meeting_context.statements[-20:]
        
        # Send evaluation result
        evaluation_data = {
            'speaker_id': speaker_id,
            'statement': text,
            'topic_relevance': evaluation['topic_relevance'],
            'novelty': evaluation['novelty'],
            'explanation': evaluation.get('explanation', ''),
            'timestamp': message.timestamp
        }
        
        self.redis_manager.send_message(
            queue="evaluation",
            msg_type=MessageType.EVALUATION,
            data=evaluation_data,
            sender="llm_processor"
        )
        
        # Print evaluation
        print(f"[EVAL] Topic: {evaluation['topic_relevance']}/10, Novelty: {evaluation['novelty']}/10")
        if evaluation.get('explanation'):
            print(f"[INFO] {evaluation['explanation']}")
    
    def handle_meeting_start(self, message):
        """Handle meeting start message"""
        data = message.data
        self.meeting_context.topic = data.get('topic', '회의 주제가 설정되지 않았습니다')
        self.meeting_context.statements = []
        
        print(f"\n=== 회의 시작 ===")
        print(f"주제: {self.meeting_context.topic}")
        print(f"모드: {data.get('mode', 'N/A')}")
        print(f"모델: {data.get('model', 'N/A')}")
        print(f"화자 수: {data.get('num_speakers', '자동')}")
        print("=" * 50)
    
    def handle_meeting_end(self, message):
        """Handle meeting end message"""
        print(f"\n=== 회의 종료 ===")
        print(f"총 발언 수: {len(self.meeting_context.statements)}")
        print("=" * 50)
    
    def set_meeting_topic(self, topic: str):
        """Set meeting topic manually"""
        self.meeting_context.topic = topic
        print(f"회의 주제 설정: {topic}")
    
    def stop_processing(self):
        """Stop processing"""
        self.running = False
    
    def cleanup(self):
        """Cleanup resources"""
        self.redis_manager.close()
        print("LLM Processor stopped.")

def main():
    """Main function"""
    processor = LLMProcessor()
    
    # Set default meeting topic if not provided
    if len(processor.meeting_context.statements) == 0:
        processor.set_meeting_topic("새로운 모바일 앱 기능 개발 및 사용자 경험 개선 방안")
    
    try:
        processor.start_processing()
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        processor.cleanup()

if __name__ == "__main__":
    main()