#!/usr/bin/env python3
"""
Redis 메시지 디버그 도구
- Redis에 있는 모든 메시지 확인
- 메시지 수동 전송 테스트
- LLM <-> Diart 통신 확인
"""

import time
from redis_communication import RedisCommunicationManager, MessageType

def main():
    print("🔍 Redis 통신 디버그 도구")
    print("=" * 50)
    
    # Redis 연결
    try:
        redis_manager = RedisCommunicationManager()
        if not redis_manager.ping():
            print("❌ Redis 서버에 연결할 수 없습니다.")
            return
        print("✅ Redis 연결 성공")
    except Exception as e:
        print(f"❌ Redis 연결 실패: {e}")
        return
    
    while True:
        print("\n" + "=" * 50)
        print("1. transcription 큐 메시지 확인")
        print("2. evaluation 큐 메시지 확인") 
        print("3. START 메시지 수동 전송")
        print("4. 테스트 TRANSCRIPTION 메시지 전송")
        print("5. 모든 큐 비우기")
        print("6. 종료")
        
        choice = input("\n선택 (1-6): ").strip()
        
        if choice == "1":
            # transcription 큐 확인
            print("\n📥 transcription 큐 메시지:")
            messages = redis_manager.check_messages("transcription", max_messages=20)
            if messages:
                for i, msg in enumerate(messages):
                    print(f"  {i+1}. Type: {msg.type}, Sender: {msg.sender}")
                    print(f"     Data: {msg.data}")
                    print(f"     Time: {time.ctime(msg.timestamp)}")
            else:
                print("  메시지 없음")
                
        elif choice == "2":
            # evaluation 큐 확인
            print("\n📥 evaluation 큐 메시지:")
            messages = redis_manager.check_messages("evaluation", max_messages=20)
            if messages:
                for i, msg in enumerate(messages):
                    print(f"  {i+1}. Type: {msg.type}, Sender: {msg.sender}")
                    print(f"     Data: {msg.data}")
                    print(f"     Time: {time.ctime(msg.timestamp)}")
            else:
                print("  메시지 없음")
                
        elif choice == "3":
            # START 메시지 전송
            topic = input("회의 주제 입력: ").strip()
            if not topic:
                topic = "테스트 회의 주제"
                
            start_data = {
                'mode': 'test',
                'model': 'small',
                'num_speakers': 2,
                'topic': topic,
                'timestamp': time.time()
            }
            
            redis_manager.send_message(
                queue="transcription",
                msg_type=MessageType.START,
                data=start_data,
                sender="debug_tool"
            )
            print(f"✅ START 메시지 전송 완료: {topic}")
            
        elif choice == "4":
            # 테스트 TRANSCRIPTION 메시지 전송
            speaker = input("화자 ID (예: SPEAKER_00): ").strip() or "SPEAKER_00"
            text = input("발언 내용: ").strip() or "테스트 발언입니다."
            
            transcription_data = {
                'speaker_id': speaker,
                'text': text,
                'timestamp': time.time()
            }
            
            redis_manager.send_message(
                queue="transcription",
                msg_type=MessageType.TRANSCRIPTION,
                data=transcription_data,
                sender="debug_tool"
            )
            print(f"✅ TRANSCRIPTION 메시지 전송 완료")
            
        elif choice == "5":
            # 모든 큐 비우기
            redis_manager.clear_queue("transcription")
            redis_manager.clear_queue("evaluation")
            print("✅ 모든 큐 비우기 완료")
            
        elif choice == "6":
            break
            
        else:
            print("❌ 잘못된 선택입니다.")
    
    redis_manager.close()
    print("👋 디버그 도구 종료")

if __name__ == "__main__":
    main()