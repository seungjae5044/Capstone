#!/usr/bin/env python3
"""
시스템 테스트용 간단한 실행 스크립트
"""

import asyncio
import aiohttp
import time
import json

async def test_api_connection():
    """API 서버 연결 테스트"""
    try:
        async with aiohttp.ClientSession() as session:
            # API 서버 상태 확인
            async with session.get('http://localhost:5001/api/status') as response:
                if response.status == 200:
                    print("✅ API 서버 연결 성공")
                    return True
                else:
                    print(f"❌ API 서버 연결 실패: {response.status}")
                    return False
    except Exception as e:
        print(f"❌ API 서버 연결 오류: {e}")
        return False

async def test_meeting_flow():
    """회의 시작/종료 흐름 테스트"""
    try:
        async with aiohttp.ClientSession() as session:
            # 회의 시작
            start_data = {
                'topic': '테스트 회의',
                'participants': ['참가자1', '참가자2', '참가자3']
            }
            
            async with session.post('http://localhost:5001/api/control', 
                                  json={'command': 'start_meeting', **start_data}) as response:
                if response.status == 200:
                    print("✅ 회의 시작 명령 성공")
                else:
                    print(f"❌ 회의 시작 실패: {response.status}")
            
            # 잠시 대기
            await asyncio.sleep(2)
            
            # 가짜 전사 데이터 전송
            transcription_data = {
                'speaker_id': 0,
                'text': '안녕하세요. 테스트 발언입니다.',
                'timestamp': time.time()
            }
            
            async with session.post('http://localhost:5001/api/transcription', 
                                  json=transcription_data) as response:
                if response.status == 200:
                    print("✅ 전사 데이터 전송 성공")
                else:
                    print(f"❌ 전사 데이터 전송 실패: {response.status}")
            
            # 데이터 확인
            async with session.get('http://localhost:5001/api/data') as response:
                if response.status == 200:
                    data = await response.json()
                    print(f"✅ 데이터 확인 성공: {len(data.get('transcriptions', []))}개 전사")
                else:
                    print(f"❌ 데이터 확인 실패: {response.status}")
            
            # 회의 종료
            async with session.post('http://localhost:5001/api/control', 
                                  json={'command': 'end_meeting'}) as response:
                if response.status == 200:
                    print("✅ 회의 종료 명령 성공")
                else:
                    print(f"❌ 회의 종료 실패: {response.status}")
                    
    except Exception as e:
        print(f"❌ 회의 흐름 테스트 오류: {e}")

async def main():
    """메인 테스트 함수"""
    print("🧪 시스템 테스트 시작")
    print("=" * 40)
    
    # API 연결 테스트
    print("\n1. API 서버 연결 테스트...")
    api_ok = await test_api_connection()
    
    if api_ok:
        print("\n2. 회의 흐름 테스트...")
        await test_meeting_flow()
    
    print("\n🧪 테스트 완료")

if __name__ == "__main__":
    asyncio.run(main())