import argparse
from dotenv import load_dotenv
from llm_evaluator import LLMEvaluator
from web_interface import app, start_background_updater
import threading

def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description='회의 평가 시스템 - LLM 프로세스')
    parser.add_argument('--meeting_topic', type=str, required=True, help='회의 주제')
    args = parser.parse_args()

    # LLM 평가 스레드 시작
    llm_evaluator = LLMEvaluator(meeting_topic=args.meeting_topic)
    llm_thread = threading.Thread(target=llm_evaluator.run, daemon=True)
    llm_thread.start()

    # 웹 인터페이스 시작
    start_background_updater()
    app.run(debug=False, use_reloader=False, port=8080)

if __name__ == '__main__':
    main() 