import multiprocessing as mp
import queue
import time
from typing import Dict, Any, Optional, List
import json
from dataclasses import dataclass, asdict
from datetime import datetime

@dataclass
class TranscriptionMessage:
    """음성 인식 결과 메시지"""
    text: str
    speaker_id: str
    timestamp: float
    confidence: float = 0.0

@dataclass
class EvaluationMessage:
    """LLM 평가 결과 메시지"""
    text: str
    speaker_id: str
    timestamp: float
    topic_relevance: int  # 1-10
    novelty: int  # 1-10

@dataclass
class SpeakerStats:
    """화자별 통계"""
    speaker_id: str
    total_sentences: int
    avg_topic_relevance: float
    avg_novelty: float
    contribution_ratio: float  # 기여도 (발화 비율)

class CommunicationManager:
    """프로세스 간 통신 관리자"""
    
    def __init__(self):
        # 큐들
        self.transcription_queue = mp.Queue()  # diart -> llm
        self.evaluation_queue = mp.Queue()    # llm -> main
        self.control_queue = mp.Queue()       # main -> processes
        
        # 공유 변수들
        self.manager = mp.Manager()
        self.shared_stats = self.manager.dict()
        self.shared_config = self.manager.dict()
        self.is_running = mp.Value('b', False)
        
        # 웹 인터페이스용 실시간 데이터
        self.live_transcriptions = self.manager.list()
        self.live_evaluations = self.manager.list()
        
    def send_transcription(self, msg: TranscriptionMessage):
        """음성 인식 결과 전송"""
        try:
            self.transcription_queue.put(asdict(msg), timeout=1)
            # 웹 인터페이스용으로도 저장
            self.live_transcriptions.append(asdict(msg))
            # 최근 100개만 유지
            if len(self.live_transcriptions) > 100:
                self.live_transcriptions.pop(0)
        except queue.Full:
            print("경고: 음성 인식 큐가 가득참")
    
    def receive_transcription(self, timeout: float = 1.0) -> Optional[TranscriptionMessage]:
        """음성 인식 결과 수신"""
        try:
            data = self.transcription_queue.get(timeout=timeout)
            return TranscriptionMessage(**data)
        except queue.Empty:
            return None
    
    def send_evaluation(self, msg: EvaluationMessage):
        """LLM 평가 결과 전송"""
        try:
            self.evaluation_queue.put(asdict(msg), timeout=1)
            # 웹 인터페이스용으로도 저장
            self.live_evaluations.append(asdict(msg))
            if len(self.live_evaluations) > 100:
                self.live_evaluations.pop(0)
        except queue.Full:
            print("경고: 평가 큐가 가득참")
    
    def receive_evaluation(self, timeout: float = 1.0) -> Optional[EvaluationMessage]:
        """LLM 평가 결과 수신"""
        try:
            data = self.evaluation_queue.get(timeout=timeout)
            return EvaluationMessage(**data)
        except queue.Empty:
            return None
    
    def send_control(self, command: str, data: Any = None):
        """제어 명령 전송"""
        control_msg = {
            'command': command,
            'data': data,
            'timestamp': time.time()
        }
        self.control_queue.put(control_msg)
    
    def receive_control(self, timeout: float = 0.1) -> Optional[Dict]:
        """제어 명령 수신"""
        try:
            return self.control_queue.get(timeout=timeout)
        except queue.Empty:
            return None
    
    def update_speaker_stats(self, stats: Dict[str, SpeakerStats]):
        """화자별 통계 업데이트"""
        for speaker_id, stat in stats.items():
            self.shared_stats[speaker_id] = asdict(stat)
    
    def get_speaker_stats(self) -> Dict[str, SpeakerStats]:
        """화자별 통계 조회"""
        return {k: SpeakerStats(**v) for k, v in self.shared_stats.items()}
    
    def set_config(self, config: Dict[str, Any]):
        """설정 업데이트"""
        self.shared_config.update(config)
    
    def get_config(self) -> Dict[str, Any]:
        """설정 조회"""
        return dict(self.shared_config)
    
    def start(self):
        """통신 시작"""
        self.is_running.value = True
    
    def stop(self):
        """통신 중지"""
        self.is_running.value = False
        # 큐 비우기
        self._clear_queue(self.transcription_queue)
        self._clear_queue(self.evaluation_queue)
        self._clear_queue(self.control_queue)
    
    def _clear_queue(self, q):
        """큐 비우기"""
        try:
            while True:
                q.get_nowait()
        except queue.Empty:
            pass 