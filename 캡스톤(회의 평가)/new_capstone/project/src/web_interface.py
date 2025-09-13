from flask import Flask, render_template, jsonify
import redis
import json
import time
from threading import Thread

app = Flask(__name__)
redis_client = redis.Redis(host='localhost', port=6379)

# 실시간 데이터 저장
evaluations = []

def update_data():
    while True:
        # 새로운 평가 결과 확인
        data = redis_client.blpop("evaluation_queue", timeout=1)
        if data:
            _, value = data
            evaluation = json.loads(value)
            evaluations.append(evaluation)
            
            # 최근 100개만 유지
            if len(evaluations) > 100:
                evaluations.pop(0)
                
        time.sleep(0.1)

def start_background_updater() -> None:
    Thread(target=update_data, daemon=True).start()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/transcriptions')
def get_transcriptions():
    # 평가 데이터에서 전사 필드만 추출해 간단 뷰 제공
    return jsonify([
        {"text": e.get("text", ""), "speaker": e.get("speaker", -1), "timestamp": e.get("timestamp")}
        for e in evaluations
    ])

@app.route('/api/evaluations')
def get_evaluations():
    return jsonify(evaluations)

if __name__ == '__main__':
    # 백그라운드에서 데이터 업데이트
    start_background_updater()
    app.run(debug=False, use_reloader=False, port=8080)