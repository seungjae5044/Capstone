# 개별 프로세스 실행 가이드

## 🚀 각 프로세스 개별 실행 방법

### 1️⃣ LLM 평가 프로세스 실행

```bash
# Terminal 1
conda activate llm
cd /Users/seungjaejeon/무제\ 폴더/project
python llm_process/llm_evaluator.py
```

**실행 시 출력:**
```
LLM Evaluator started. Waiting for transcriptions...
```

### 2️⃣ DIART 음성 처리 프로세스 실행

```bash
# Terminal 2  
conda activate diart
cd /Users/seungjaejeon/무제\ 폴더/project
python diart_process/diart_processor.py
```

**실행 시 출력:**
```
Waiting for meeting start signal...
Loading Whisper model...
Initializing diart...
```

### 3️⃣ 웹 인터페이스 프로세스 실행

```bash
# Terminal 3
conda activate interface
cd /Users/seungjaejeon/무제\ 폴더/project
pip install flask flask-socketio gevent reportlab  # 필요시
python interface_process/app.py
```

**실행 시 출력:**
```
Starting web interface on http://localhost:8001
```

## 📋 실행 순서

1. **LLM 프로세스 먼저 시작** (가장 오래 걸림)
2. **DIART 프로세스 시작** (모델 로딩 필요)
3. **인터페이스 프로세스 시작** (가장 빠름)
4. **브라우저에서 http://localhost:8001 접속**

## 🔄 프로세스 간 통신 흐름

```
웹 인터페이스 → DIART (회의 시작 신호)
웹 인터페이스 → LLM (회의 주제 전달)
DIART → LLM (음성 텍스트 전송)
LLM → 웹 인터페이스 (평가 결과 전송)
```

## 🧪 개별 테스트 방법

### LLM 프로세스만 테스트
```bash
conda activate llm
cd /Users/seungjaejeon/무제\ 폴더/project
python -c "
import sys
sys.path.append('shared')
sys.path.append('llm_process')
from llm_evaluator import LLMEvaluator
from communication import CommunicationManager
comm = CommunicationManager()
evaluator = LLMEvaluator(comm)
evaluator.meeting_topic = 'AI 개발 회의'
score = evaluator.evaluate_topic_relevance('머신러닝 알고리즘에 대해 논의해봅시다')
print(f'평가 점수: {score}/10')
"
```

### DIART 프로세스만 테스트  
```bash
conda activate diart
cd /Users/seungjaejeon/무제\ 폴더/project
python -c "
import sys
sys.path.append('shared')
sys.path.append('diart_process')
from diart_processor import DiartProcessor
from communication import CommunicationManager
comm = CommunicationManager()
processor = DiartProcessor(comm)
print('DIART 프로세서 초기화 성공')
"
```

### 웹 인터페이스만 테스트
```bash
conda activate interface
cd /Users/seungjaejeon/무제\ 폴더/project
python -c "
import sys
sys.path.append('shared')
sys.path.append('interface_process')
from app import app
print('Flask 앱 로드 성공')
"
```

## 🐛 개별 디버깅

### 각 프로세스 로그 확인
- **LLM**: 평가 점수 출력 확인
- **DIART**: 음성 인식 결과 확인  
- **Interface**: 웹소켓 연결 상태 확인

### 프로세스 종료
```bash
# Ctrl+C로 각 터미널에서 개별 종료
# 또는 프로세스 강제 종료:
pkill -f llm_evaluator.py
pkill -f diart_processor.py  
pkill -f app.py
```

## ✅ 장점

1. **디버깅 용이**: 각 프로세스별 로그 분리
2. **개발 효율성**: 수정한 프로세스만 재시작
3. **안정성**: 한 프로세스 오류가 전체에 영향 안줌
4. **자원 관리**: 필요한 프로세스만 실행 가능

## 🔧 문제 해결

프로세스 간 통신이 안되면:
1. 모든 프로세스가 같은 working directory에서 실행되는지 확인
2. shared/communication.py의 multiprocessing 설정 확인
3. 각 프로세스가 올바른 conda 환경에서 실행되는지 확인