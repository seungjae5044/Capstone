"""
Web interface for real-time meeting evaluation system
"""
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'shared'))

from flask import Flask, render_template, request, jsonify, session
from flask_socketio import SocketIO, emit
import threading
import time
from datetime import datetime
import json
from typing import Dict, List

from redis_communication import RedisCommunicationManager, MessageType

app = Flask(__name__)
app.config['SECRET_KEY'] = 'meeting_eval_secret_key'
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='gevent')

class InterfaceManager:
    def __init__(self):
        self.comm_manager = RedisCommunicationManager()
        self.meeting_active = False
        self.meeting_data = {
            'topic': '',
            'participants': [],
            'start_time': None,
            'transcriptions': [],
            'scores': {},
            'evaluations': []
        }
        self.is_running = True
        
    def start_meeting(self, topic: str, participants: List[str]):
        """Start a new meeting"""
        self.meeting_data = {
            'topic': topic,
            'participants': participants,
            'start_time': datetime.now(),
            'transcriptions': [],
            'scores': {},
            'evaluations': []
        }
        self.meeting_active = True
        
        # Send start signals to other processes
        meeting_info = {
            'topic': topic,
            'participants': participants,
            'start_time': self.meeting_data['start_time'].isoformat()
        }
        
        self.comm_manager.send_message(
            'control',
            MessageType.START,
            meeting_info,
            'interface'
        )
        
        # Emit to web clients
        socketio.emit('meeting_started', meeting_info)
        print(f"Meeting started: {topic}")
    
    def end_meeting(self):
        """End the current meeting"""
        if not self.meeting_active:
            return
            
        self.meeting_active = False
        
        # Send end signals
        self.comm_manager.send_message(
            'control',
            MessageType.STOP,
            {},
            'interface'
        )
        
        # Emit to web clients
        socketio.emit('meeting_ended', {})
        print("Meeting ended")
    
    def process_messages(self):
        """Process incoming messages from other processes"""
        while self.is_running:
            try:
                # Check for evaluation messages
                eval_msg = self.comm_manager.receive_message('evaluation', timeout=0.1)
                if eval_msg:
                    if eval_msg.type == MessageType.EVALUATION:
                        self.handle_evaluation(eval_msg.data)
                
                time.sleep(0.01)
                
            except Exception as e:
                print(f"Error processing messages: {e}")
                time.sleep(0.1)
    
    def handle_evaluation(self, data: Dict):
        """Handle evaluation results from LLM"""
        evaluation = {
            'text': data['sentence'],
            'speaker_id': data['speaker_id'],
            'topic_score': data['topic_score'],
            'novelty_score': data['novelty_score'],
            'timestamp': data['timestamp']
        }
        
        self.meeting_data['evaluations'].append(evaluation)
        
        # Emit to web clients
        socketio.emit('new_evaluation', evaluation)
    
    def handle_scores_update(self, scores: Dict):
        """Handle score updates from LLM"""
        self.meeting_data['scores'] = scores
        
        # Emit to web clients
        socketio.emit('scores_updated', scores)
    
    def handle_meeting_summary(self, data: Dict):
        """Handle final meeting summary"""
        summary = data['summary']
        
        # Emit to web clients
        socketio.emit('meeting_summary', summary)
        
        # Generate PDF report
        self.generate_pdf_report(summary)
    
    def generate_pdf_report(self, summary: Dict):
        """Generate PDF report (placeholder)"""
        # This would use libraries like reportlab or weasyprint
        print("PDF report generation would happen here")
        print(f"Summary data: {json.dumps(summary, indent=2)}")
    
    def get_meeting_status(self):
        """Get current meeting status"""
        return {
            'active': self.meeting_active,
            'data': self.meeting_data if self.meeting_active else None
        }

# Global interface manager
interface_manager = None

@app.route('/')
def index():
    """Main interface page"""
    return render_template('index.html')

@app.route('/api/start_meeting', methods=['POST'])
def start_meeting():
    """API endpoint to start a meeting"""
    try:
        data = request.get_json()
        topic = data.get('topic', '')
        participants = data.get('participants', [])
        
        if not topic or not participants:
            return jsonify({'error': 'Topic and participants required'}), 400
        
        interface_manager.start_meeting(topic, participants)
        return jsonify({'success': True})
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/end_meeting', methods=['POST'])
def end_meeting():
    """API endpoint to end a meeting"""
    try:
        interface_manager.end_meeting()
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/meeting_status')
def meeting_status():
    """Get current meeting status"""
    return jsonify(interface_manager.get_meeting_status())

@socketio.on('connect')
def handle_connect():
    """Handle client connection"""
    print('Client connected')
    emit('connected', {'data': 'Connected to meeting evaluation system'})

@socketio.on('disconnect')
def handle_disconnect():
    """Handle client disconnection"""
    print('Client disconnected')

def run_message_processor():
    """Run message processor in background thread"""
    interface_manager.process_messages()

def main():
    global interface_manager
    interface_manager = InterfaceManager()
    
    # Start message processing thread
    processor_thread = threading.Thread(target=run_message_processor)
    processor_thread.daemon = True
    processor_thread.start()
    
    # Start Flask-SocketIO server
    print("Starting web interface on http://localhost:8001")
    socketio.run(app, host='0.0.0.0', port=8001, debug=False)

if __name__ == '__main__':
    main()