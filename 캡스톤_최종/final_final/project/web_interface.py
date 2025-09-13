import json
import os
import threading
import time
from datetime import datetime

from flask import Flask, jsonify, render_template, request
from flask_socketio import SocketIO, emit

from config import WEB_HOST, WEB_PORT

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key'
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

class WebInterface:
    def __init__(self):
        self.meeting_active = False
        self.meeting_topic = ""
        self.participants = []
        
        # 실시간 데이터 저장
        self.transcriptions = []
        self.evaluations = []
        self.speaker_averages = {}
        self.meeting_summary = None
        
        # 화자별 색상 매핑
        self.speaker_colors = {
            0: "#FF6B6B",  # 빨강
            1: "#4ECDC4",  # 청록
            2: "#45B7D1",  # 파랑
            3: "#96CEB4",  # 초록
            4: "#FFEAA7",  # 노랑
            5: "#DDA0DD",  # 보라
            6: "#FFB347",  # 주황
            7: "#98D8C8",  # 민트
            8: "#F7DC6F",  # 골드
            9: "#BB8FCE"   # 라벤더
        }

    def get_speaker_color(self, speaker_id):
        """화자별 색상 반환"""
        return self.speaker_colors.get(speaker_id, "#808080")
    
    def add_transcription(self, transcription_data):
        """전사 데이터 추가"""
        self.transcriptions.append(transcription_data)
        # 실시간으로 클라이언트에게 전송
        socketio.emit('new_transcription', transcription_data)
    
    def add_evaluation(self, evaluation_data):
        """평가 데이터 추가"""
        self.evaluations.append(evaluation_data)
        # 실시간으로 클라이언트에게 전송
        socketio.emit('new_evaluation', evaluation_data)
    
    def update_speaker_averages(self, speaker_data):
        """화자별 평균 업데이트"""
        self.speaker_averages.update(speaker_data)
        # 실시간으로 클라이언트에게 전송
        socketio.emit('speaker_averages_update', speaker_data)
    
    def update_meeting_summary(self, summary_data):
        """회의 요약 업데이트"""
        self.meeting_summary = summary_data
        # 실시간으로 클라이언트에게 전송
        socketio.emit('meeting_summary_update', summary_data)

# 전역 인터페이스 인스턴스
interface = WebInterface()

@app.route('/')
def index():
    """메인 페이지"""
    return render_template('index.html')

@app.route('/api/start_meeting', methods=['POST'])
def start_meeting():
    """회의 시작 API"""
    try:
        data = request.get_json()
        topic = data.get('topic', '')
        participants = data.get('participants', [])
        
        interface.meeting_topic = topic
        interface.participants = participants
        interface.meeting_active = True
        
        # 데이터 초기화
        interface.transcriptions = []
        interface.evaluations = []
        interface.speaker_averages = {}
        interface.meeting_summary = None
        
        # 클라이언트에게 회의 시작 알림
        socketio.emit('meeting_started', {
            'topic': topic,
            'participants': participants
        })
        
        return jsonify({'status': 'success', 'message': '회의가 시작되었습니다.'})
        
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

@app.route('/api/end_meeting', methods=['POST'])
def end_meeting():
    """회의 종료 API"""
    try:
        interface.meeting_active = False
        
        # 클라이언트에게 회의 종료 알림
        socketio.emit('meeting_ended', {
            'summary': interface.meeting_summary
        })
        
        return jsonify({'status': 'success', 'message': '회의가 종료되었습니다.'})
        
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

@app.route('/api/get_data')
def get_data():
    """현재 데이터 반환 API"""
    return jsonify({
        'meeting_active': interface.meeting_active,
        'meeting_topic': interface.meeting_topic,
        'participants': interface.participants,
        'transcriptions': interface.transcriptions,
        'evaluations': interface.evaluations,
        'speaker_averages': interface.speaker_averages,
        'meeting_summary': interface.meeting_summary
    })

# diart_processor에서 전송하는 전사 데이터 수신
@app.route('/api/transcription', methods=['POST'])
def receive_transcription():
    """전사 데이터 수신"""
    try:
        data = request.get_json()
        print(f"전사 데이터 수신: {data}")
        
        # 화자 색상 추가
        speaker_id = data.get('speaker_id', 0)
        data['speaker_color'] = interface.get_speaker_color(speaker_id)
        data['timestamp'] = datetime.now().isoformat()
        
        interface.add_transcription(data)
        
        return jsonify({'status': 'success'})
        
    except Exception as e:
        print(f"전사 데이터 수신 오류: {e}")
        return jsonify({'status': 'error', 'message': str(e)})

# llm_evaluator에서 전송하는 평가 데이터 수신
@app.route('/api/evaluation', methods=['POST'])
def receive_evaluation():
    """평가 데이터 수신"""
    try:
        data = request.get_json()
        print(f"평가 데이터 수신: {data}")
        
        data['timestamp'] = datetime.now().isoformat()
        interface.add_evaluation(data)
        
        return jsonify({'status': 'success'})
        
    except Exception as e:
        print(f"평가 데이터 수신 오류: {e}")
        return jsonify({'status': 'error', 'message': str(e)})

# 회의 요약 데이터 수신
@app.route('/api/summary', methods=['POST'])
def receive_summary():
    """회의 요약 데이터 수신"""
    try:
        data = request.get_json()
        print(f"회의 요약 데이터 수신: {data}")
        
        data['timestamp'] = datetime.now().isoformat()
        interface.update_meeting_summary(data)
        
        return jsonify({'status': 'success'})
        
    except Exception as e:
        print(f"회의 요약 데이터 수신 오류: {e}")
        return jsonify({'status': 'error', 'message': str(e)})

# 화자별 평균 데이터 수신
@app.route('/api/speaker_averages', methods=['POST'])
def receive_speaker_averages():
    """화자별 평균 데이터 수신"""
    try:
        data = request.get_json()
        print(f"화자별 평균 데이터 수신: {data}")
        
        interface.update_speaker_averages(data)
        
        return jsonify({'status': 'success'})
        
    except Exception as e:
        print(f"화자별 평균 데이터 수신 오류: {e}")
        return jsonify({'status': 'error', 'message': str(e)})

@socketio.on('connect')
def handle_connect():
    """웹소켓 연결 처리"""
    print('클라이언트가 연결되었습니다.')
    emit('connected', {'status': 'connected'})
    
    # 현재 상태 전송
    emit('current_state', {
        'meeting_active': interface.meeting_active,
        'meeting_topic': interface.meeting_topic,
        'participants': interface.participants,
        'transcriptions': interface.transcriptions,
        'evaluations': interface.evaluations,
        'speaker_averages': interface.speaker_averages,
        'meeting_summary': interface.meeting_summary
    })

@socketio.on('disconnect')
def handle_disconnect():
    """웹소켓 연결 해제 처리"""
    print('클라이언트가 연결 해제되었습니다.')

@socketio.on('request_data')
def handle_request_data():
    """데이터 요청 처리"""
    emit('data_update', {
        'transcriptions': interface.transcriptions,
        'evaluations': interface.evaluations,
        'speaker_averages': interface.speaker_averages,
        'meeting_summary': interface.meeting_summary
    })

if __name__ == '__main__':
    # 템플릿 폴더 생성
    os.makedirs('templates', exist_ok=True)
    
    print(f"웹 인터페이스가 {WEB_HOST}:{WEB_PORT}에서 시작됩니다...")
    print("다른 프로세스들이 이 주소로 데이터를 전송할 수 있습니다.")
    
    # Flask 앱 실행
    socketio.run(app, host=WEB_HOST, port=WEB_PORT, debug=True)