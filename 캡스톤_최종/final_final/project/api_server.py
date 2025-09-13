import json
import logging
import threading
import time
from collections import defaultdict
from datetime import datetime

from flask import Flask, jsonify, request
from flask_cors import CORS

from config import (API_HOST, API_PORT, ENDPOINT_CONTROL, ENDPOINT_EVALUATION, 
                    ENDPOINT_SUMMARY, ENDPOINT_TRANSCRIPTION)

# 로깅 설정
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

class APIServer:
    def __init__(self):
        """API 서버 초기화"""
        self.meeting_active = False
        self.meeting_topic = ""
        self.participants = []
        
        # 데이터 저장소
        self.transcriptions = []
        self.evaluations = []
        self.speaker_averages = {}
        self.meeting_summary = None
        
        # 콜백 함수들 (웹소켓 이벤트 전송용)
        self.callbacks = {
            'transcription': [],
            'evaluation': [],
            'speaker_averages': [],
            'summary': [],
            'control': []
        }
        
        logger.info("API 서버 초기화 완료")

    def register_callback(self, event_type, callback):
        """콜백 함수 등록"""
        if event_type in self.callbacks:
            self.callbacks[event_type].append(callback)

    def notify_callbacks(self, event_type, data):
        """등록된 콜백 함수들 호출"""
        for callback in self.callbacks.get(event_type, []):
            try:
                callback(data)
            except Exception as e:
                logger.error(f"콜백 실행 오류: {e}")

    def add_transcription(self, data):
        """변환된 텍스트 추가"""
        transcription_data = {
            'speaker_id': data['speaker_id'],
            'text': data['text'],
            'timestamp': data['timestamp'],
            'time': datetime.now().strftime("%H:%M:%S")
        }
        self.transcriptions.append(transcription_data)
        
        # 콜백 호출
        self.notify_callbacks('transcription', transcription_data)
        logger.info(f"변환 텍스트 추가: 화자 {data['speaker_id']}")

    def add_evaluation(self, data):
        """평가 결과 추가"""
        evaluation_data = {
            'speaker_id': data['speaker_id'],
            'text': data['text'],
            'topic_relevance': data['topic_relevance'],
            'novelty': data['novelty'],
            'explanation': data.get('explanation', ''),
            'timestamp': data['timestamp'],
            'time': datetime.now().strftime("%H:%M:%S")
        }
        self.evaluations.append(evaluation_data)
        
        # 콜백 호출
        self.notify_callbacks('evaluation', evaluation_data)
        logger.info(f"평가 결과 추가: 화자 {data['speaker_id']}")

    def update_speaker_averages(self, data):
        """화자별 평균 점수 업데이트"""
        self.speaker_averages = data
        self.notify_callbacks('speaker_averages', data)
        logger.info("화자별 평균 점수 업데이트")

    def set_meeting_summary(self, data):
        """회의 요약 설정"""
        self.meeting_summary = data
        self.notify_callbacks('summary', data)
        logger.info("회의 요약 설정")

    def handle_control_message(self, data):
        """제어 메시지 처리"""
        command = data.get('command')
        
        if command == 'start_meeting':
            self.meeting_active = True
            self.meeting_topic = data.get('topic', '')
            self.participants = data.get('participants', [])
            
            # 데이터 초기화
            self.transcriptions = []
            self.evaluations = []
            self.speaker_averages = {}
            self.meeting_summary = None
            
            logger.info(f"회의 시작: {self.meeting_topic}")
            
        elif command == 'end_meeting':
            self.meeting_active = False
            logger.info("회의 종료")
        
        # 콜백 호출
        self.notify_callbacks('control', data)

# 전역 API 서버 인스턴스
api_server = APIServer()

# API 엔드포인트들
@app.route(ENDPOINT_TRANSCRIPTION, methods=['POST'])
def receive_transcription():
    """변환된 텍스트 수신"""
    try:
        data = request.get_json()
        api_server.add_transcription(data)
        return jsonify({'status': 'success'})
    except Exception as e:
        logger.error(f"변환 텍스트 수신 오류: {e}")
        return jsonify({'status': 'error', 'message': str(e)}), 400

@app.route(ENDPOINT_EVALUATION, methods=['POST'])
def receive_evaluation():
    """평가 결과 수신"""
    try:
        data = request.get_json()
        
        if data.get('type') == 'speaker_averages':
            api_server.update_speaker_averages(data['data'])
        else:
            api_server.add_evaluation(data)
            
        return jsonify({'status': 'success'})
    except Exception as e:
        logger.error(f"평가 결과 수신 오류: {e}")
        return jsonify({'status': 'error', 'message': str(e)}), 400

@app.route(ENDPOINT_CONTROL, methods=['POST'])
def receive_control():
    """제어 메시지 수신"""
    try:
        data = request.get_json()
        api_server.handle_control_message(data)
        return jsonify({'status': 'success'})
    except Exception as e:
        logger.error(f"제어 메시지 수신 오류: {e}")
        return jsonify({'status': 'error', 'message': str(e)}), 400

@app.route(ENDPOINT_SUMMARY, methods=['POST'])
def receive_summary():
    """회의 요약 수신"""
    try:
        data = request.get_json()
        api_server.set_meeting_summary(data)
        return jsonify({'status': 'success'})
    except Exception as e:
        logger.error(f"회의 요약 수신 오류: {e}")
        return jsonify({'status': 'error', 'message': str(e)}), 400

@app.route('/api/data', methods=['GET'])
def get_data():
    """현재 데이터 반환"""
    return jsonify({
        'meeting_active': api_server.meeting_active,
        'meeting_topic': api_server.meeting_topic,
        'participants': api_server.participants,
        'transcriptions': api_server.transcriptions,
        'evaluations': api_server.evaluations,
        'speaker_averages': api_server.speaker_averages,
        'meeting_summary': api_server.meeting_summary
    })

@app.route('/api/status', methods=['GET'])
def get_status():
    """서버 상태 확인"""
    return jsonify({
        'status': 'running',
        'timestamp': datetime.now().isoformat()
    })

if __name__ == '__main__':
    logger.info(f"API 서버를 {API_HOST}:{API_PORT}에서 시작합니다...")
    app.run(host=API_HOST, port=API_PORT, debug=True) 