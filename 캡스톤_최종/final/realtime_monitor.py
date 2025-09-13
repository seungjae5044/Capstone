import os
import sys
import time
from collections import deque
from datetime import datetime

# Fix BrokenPipeError issues
try:
    from fix_broken_pipe import init_safe_io
    init_safe_io()
except ImportError:
    pass

sys.path.append(os.path.join(os.path.dirname(__file__), 'diart'))

from redis_communication import RedisCommunicationManager, MessageType

class RealtimeMonitor:
    def __init__(self, max_display_messages=20):
        self.redis_manager = RedisCommunicationManager()
        self.max_display_messages = max_display_messages
        self.messages = deque(maxlen=max_display_messages)
        self.running = False
        self.stats = {
            'total_statements': 0,
            'avg_topic_relevance': 0,
            'avg_novelty': 0,
            'speakers': set()
        }
        
    def clear_screen(self):
        """Clear terminal screen"""
        os.system('cls' if os.name == 'nt' else 'clear')
    
    def format_timestamp(self, timestamp):
        """Format timestamp for display"""
        return datetime.fromtimestamp(timestamp).strftime("%H:%M:%S")
    
    def update_stats(self, evaluation_data):
        """Update statistics"""
        self.stats['total_statements'] += 1
        self.stats['speakers'].add(evaluation_data['speaker_id'])
        
        # Calculate running averages
        current_avg_topic = self.stats['avg_topic_relevance']
        current_avg_novelty = self.stats['avg_novelty']
        count = self.stats['total_statements']
        
        self.stats['avg_topic_relevance'] = (
            (current_avg_topic * (count - 1) + evaluation_data['topic_relevance']) / count
        )
        self.stats['avg_novelty'] = (
            (current_avg_novelty * (count - 1) + evaluation_data['novelty']) / count
        )
    
    def display_header(self):
        """Display header with statistics"""
        print("=" * 80)
        print("🎤 실시간 회의 평가 모니터")
        print("=" * 80)
        print(f"총 발언: {self.stats['total_statements']} | "
              f"화자 수: {len(self.stats['speakers'])} | "
              f"평균 주제일치: {self.stats['avg_topic_relevance']:.1f}/10 | "
              f"평균 신규성: {self.stats['avg_novelty']:.1f}/10")
        print("=" * 80)
        print()
    
    def display_message(self, msg_data):
        """Display a single message with evaluation"""
        timestamp = self.format_timestamp(msg_data['timestamp'])
        speaker = msg_data['speaker_id']
        statement = msg_data['statement']
        topic_score = msg_data['topic_relevance']
        novelty_score = msg_data['novelty']
        
        # Color coding for scores
        def get_color(score):
            if score >= 8:
                return "🟢"  # Green
            elif score >= 6:
                return "🟡"  # Yellow
            elif score >= 4:
                return "🟠"  # Orange
            else:
                return "🔴"  # Red
        
        topic_color = get_color(topic_score)
        novelty_color = get_color(novelty_score)
        
        print(f"[{timestamp}] {speaker}")
        print(f"💬 {statement}")
        print(f"📊 주제일치: {topic_color} {topic_score}/10 | 신규성: {novelty_color} {novelty_score}/10")
        print("-" * 80)
    
    def refresh_display(self):
        """Refresh the entire display"""
        self.clear_screen()
        self.display_header()
        
        if not self.messages:
            print("⏳ 평가 결과를 기다리는 중...")
            print("\n💡 팁: diart 프로세스에서 음성을 입력하면 평가 결과가 여기에 표시됩니다.")
        else:
            print("📝 최근 발언 및 평가:")
            print()
            for msg_data in self.messages:
                self.display_message(msg_data)
    
    def start_monitoring(self):
        """Start monitoring Redis for evaluation results"""
        self.running = True
        print("실시간 모니터 시작...")
        
        # Check Redis connection
        if not self.redis_manager.ping():
            print("ERROR: Redis 서버에 연결할 수 없습니다!")
            return
        
        # Initial display
        self.refresh_display()
        
        while self.running:
            try:
                # Receive evaluation messages
                message = self.redis_manager.receive_message("evaluation", timeout=1)
                
                if message and message.type == MessageType.EVALUATION:
                    msg_data = message.data
                    self.messages.append(msg_data)
                    self.update_stats(msg_data)
                    self.refresh_display()
                
            except KeyboardInterrupt:
                print("\n모니터를 종료합니다...")
                break
            except Exception as e:
                print(f"Error: {e}")
                time.sleep(1)
        
        self.cleanup()
    
    def stop_monitoring(self):
        """Stop monitoring"""
        self.running = False
    
    def cleanup(self):
        """Cleanup resources"""
        self.redis_manager.close()
        print("모니터가 종료되었습니다.")

def main():
    """Main function"""
    monitor = RealtimeMonitor()
    
    try:
        monitor.start_monitoring()
    except KeyboardInterrupt:
        print("\n종료 중...")
    finally:
        monitor.cleanup()

if __name__ == "__main__":
    main()