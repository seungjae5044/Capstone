#!/usr/bin/env python3
"""
실시간 회의 평가 시스템 메인 컨트롤러
"""

import os
import sys
import time
import signal
import subprocess
import multiprocessing as mp
from pathlib import Path
import threading
from typing import Dict, Any, Optional
import json

# 프로젝트 루트 경로 추가
project_root = Path(__file__).parent
sys.path.append(str(project_root))

from communication import CommunicationManager, SpeakerStats
from web_interface import WebInterface
from report_generator import ReportGenerator

class MeetingEvaluationSystem:
    """실시간 회의 평가 시스템 메인 클래스"""
    
    def __init__(self):
        self.comm_manager = CommunicationManager()
        self.web_interface = WebInterface(self.comm_manager)
        self.report_generator = ReportGenerator()
        
        # 프로세스 관리
        self.diart_process = None
        self.llm_process = None
        self.web_thread = None
        
        # 회의 설정
        self.meeting_config = {}
        self.is_running = False
        
        # 신호 처리
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
    
    def _signal_handler(self, signum, frame):
        """시그널 핸들러 (Ctrl+C 등)"""
        print("\n🛑 시스템 종료 신호 수신...")
        self.stop_system()
        sys.exit(0)
    
    def setup_meeting(self):
        """회의 설정"""
        print("=" * 60)
        print("🎯 실시간 회의 평가 시스템")
        print("=" * 60)
        
        # 회의 정보 입력
        topic = input("📋 회의 주제를 입력하세요: ").strip()
        if not topic:
            topic = "일반 회의"
        
        try:
            num_participants = int(input("👥 참여자 수를 입력하세요 (기본 2명): ") or "2")
            if num_participants < 1:
                num_participants = 2
        except ValueError:
            num_participants = 2
        
        # 모드 선택
        print("\n📂 음성 입력 모드를 선택하세요:")
        print("1. 실시간 마이크 입력")
        print("2. 파일 기반 테스트 (data1.wav 사용)")
        
        mode_choice = input("선택 (1 또는 2, 기본 2): ").strip()
        use_file = mode_choice != "1"
        
        self.meeting_config = {
            'meeting_topic': topic,
            'num_participants': num_participants,
            'use_file': use_file,
            'audio_file': str(Path(__file__).parent.parent / "data1.wav") if use_file else None
        }
        
        # 설정을 통신 매니저에 저장
        self.comm_manager.set_config(self.meeting_config)
        
        print(f"\n✅ 회의 설정 완료:")
        print(f"   주제: {topic}")
        print(f"   참여자: {num_participants}명")
        print(f"   모드: {'파일 테스트' if use_file else '실시간 마이크'}")
        
        return True
    
    def start_system(self):
        """시스템 시작"""
        print("\n🚀 시스템 시작 중...")
        
        try:
            # 통신 매니저 시작
            self.comm_manager.start()
            
            # 웹 인터페이스 백그라운드 시작
            self.web_thread = self.web_interface.start_background_server()
            
            # 프로세스 시작
            self._start_processes()
            
            self.is_running = True
            print("✅ 시스템 시작 완료!")
            print(f"🌐 웹 대시보드: http://localhost:8000")
            
            return True
            
        except Exception as e:
            print(f"❌ 시스템 시작 실패: {e}")
            self.stop_system()
            return False
    
    def _start_processes(self):
        """서브 프로세스 시작"""
        
        # Diart 프로세스 시작
        print("🎤 음성 처리 프로세스 시작 중...")
        diart_cmd = self._get_diart_command()
        self.diart_process = subprocess.Popen(
            diart_cmd,
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        
        # LLM 프로세스 시작
        print("🧠 LLM 평가 프로세스 시작 중...")
        llm_cmd = self._get_llm_command()
        self.llm_process = subprocess.Popen(
            llm_cmd,
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        
        # 프로세스 모니터링 스레드 시작
        threading.Thread(target=self._monitor_processes, daemon=True).start()
        
        # 잠시 대기 (프로세스 초기화)
        time.sleep(3)
    
    def _get_diart_command(self) -> str:
        """Diart 프로세스 실행 명령어 생성"""
        script_path = project_root / "diart_process.py"
        
        if self.meeting_config.get('use_file', True):
            audio_file = self.meeting_config.get('audio_file', '')
            return f"conda run -n diart python {script_path} --file {audio_file}"
        else:
            return f"conda run -n diart python {script_path} --mic"
    
    def _get_llm_command(self) -> str:
        """LLM 프로세스 실행 명령어 생성"""
        script_path = project_root / "llm_process.py"
        return f"conda run -n llm python {script_path}"
    
    def _monitor_processes(self):
        """프로세스 모니터링"""
        while self.is_running:
            # Diart 프로세스 확인
            if self.diart_process and self.diart_process.poll() is not None:
                print("⚠️  음성 처리 프로세스가 종료됨")
                
            # LLM 프로세스 확인
            if self.llm_process and self.llm_process.poll() is not None:
                print("⚠️  LLM 평가 프로세스가 종료됨")
            
            time.sleep(5)
    
    def run_meeting(self):
        """회의 실행"""
        if not self.is_running:
            print("❌ 시스템이 시작되지 않았습니다.")
            return
        
        print("\n" + "=" * 60)
        print("🎤 회의 시작!")
        print("=" * 60)
        print("💡 명령어:")
        print("   - 'stop' 또는 'quit': 회의 종료")
        print("   - 'stats': 현재 통계 조회")
        print("   - 'web': 웹 대시보드 URL 표시")
        print("=" * 60)
        
        try:
            while self.is_running:
                # 사용자 입력 처리
                user_input = input().strip().lower()
                
                if user_input in ['stop', 'quit', 'exit']:
                    break
                elif user_input == 'stats':
                    self._show_current_stats()
                elif user_input == 'web':
                    print("🌐 웹 대시보드: http://localhost:8000")
                elif user_input == 'help':
                    print("💡 사용 가능한 명령어: stop, stats, web, help")
                
                time.sleep(0.1)
                
        except KeyboardInterrupt:
            print("\n⏹️  회의 중단됨")
        
        print("\n📊 회의 종료 처리 중...")
        self._end_meeting()
    
    def _show_current_stats(self):
        """현재 통계 표시"""
        stats = self.comm_manager.get_speaker_stats()
        
        if not stats:
            print("📊 아직 분석된 데이터가 없습니다.")
            return
        
        print("\n📊 현재 화자별 통계:")
        print("-" * 50)
        for speaker_id, stat in stats.items():
            print(f"{speaker_id:12} | "
                  f"발화: {stat.total_sentences:3}개 | "
                  f"주제: {stat.avg_topic_relevance:4.1f} | "
                  f"신규: {stat.avg_novelty:4.1f} | "
                  f"기여: {stat.contribution_ratio:5.1f}%")
        print("-" * 50)
    
    def _end_meeting(self):
        """회의 종료 처리"""
        
        # 프로세스에 종료 신호 전송
        self.comm_manager.send_control('stop')
        
        # 통계 수집
        final_stats = self.comm_manager.get_speaker_stats()
        
        if final_stats:
            print("📈 최종 통계:")
            self._show_current_stats()
            
            # 회의 요약 생성 (LLM 프로세스가 아직 살아있다면)
            summary = self._generate_meeting_summary()
            
            # 보고서 생성
            print("📄 보고서 생성 중...")
            try:
                meeting_data = {
                    'config': self.meeting_config,
                    'stats': final_stats
                }
                
                # 스탯 데이터 변환 (SpeakerStats -> dict)
                stats_dict = {}
                for speaker_id, stat in final_stats.items():
                    if hasattr(stat, '__dict__'):
                        stats_dict[speaker_id] = stat.__dict__
                    else:
                        stats_dict[speaker_id] = stat
                
                report_path = self.report_generator.generate_report(
                    meeting_data, stats_dict, summary
                )
                print(f"✅ 보고서 저장: {report_path}")
                
                # 보고서 자동 열기 (선택사항)
                if input("📖 보고서를 브라우저에서 열까요? (y/N): ").lower() == 'y':
                    os.system(f"open {report_path}")  # macOS
                
            except Exception as e:
                print(f"❌ 보고서 생성 실패: {e}")
        
        else:
            print("📊 분석된 데이터가 없어 보고서를 생성하지 않습니다.")
    
    def _generate_meeting_summary(self) -> str:
        """회의 요약 생성"""
        try:
            # LLM 프로세스를 통해 요약 생성 요청
            # 여기서는 간단한 기본 요약 반환
            stats = self.comm_manager.get_speaker_stats()
            
            if not stats:
                return "회의 데이터가 부족하여 요약을 생성할 수 없습니다."
            
            total_sentences = sum(stat.total_sentences for stat in stats.values())
            avg_topic = sum(stat.avg_topic_relevance for stat in stats.values()) / len(stats)
            avg_novelty = sum(stat.avg_novelty for stat in stats.values()) / len(stats)
            
            summary = f"""
이번 '{self.meeting_config['meeting_topic']}' 회의에서는 총 {total_sentences}개의 발언이 있었습니다.
전체 평균 주제일치성은 {avg_topic:.1f}점, 신규성은 {avg_novelty:.1f}점을 기록했습니다.
{len(stats)}명의 참여자가 각각 다양한 기여도를 보여주었으며, 
전반적으로 {'활발한' if avg_topic > 7 else '보통의'} 회의 참여도를 보였습니다.
            """.strip()
            
            return summary
            
        except Exception as e:
            print(f"요약 생성 오류: {e}")
            return "회의 요약 생성 중 오류가 발생했습니다."
    
    def stop_system(self):
        """시스템 중지"""
        if not self.is_running:
            return
        
        print("🛑 시스템 종료 중...")
        self.is_running = False
        
        # 통신 매니저 중지
        self.comm_manager.stop()
        
        # 프로세스 종료
        if self.diart_process:
            self.diart_process.terminate()
            try:
                self.diart_process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.diart_process.kill()
        
        if self.llm_process:
            self.llm_process.terminate()
            try:
                self.llm_process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.llm_process.kill()
        
        print("✅ 시스템 종료 완료")

def main():
    """메인 함수"""
    
    # 시스템 초기화
    system = MeetingEvaluationSystem()
    
    try:
        # 회의 설정
        if not system.setup_meeting():
            return
        
        # 시스템 시작
        if not system.start_system():
            return
        
        # 회의 실행
        system.run_meeting()
        
    except KeyboardInterrupt:
        print("\n⏹️  사용자에 의해 중단됨")
    except Exception as e:
        print(f"❌ 시스템 오류: {e}")
    finally:
        system.stop_system()

if __name__ == "__main__":
    # 멀티프로세싱 지원을 위한 설정
    mp.set_start_method('spawn', force=True)
    main() 