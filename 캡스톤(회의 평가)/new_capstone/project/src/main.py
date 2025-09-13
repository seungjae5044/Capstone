import argparse
import os
from dotenv import load_dotenv
from audio_processor import AudioProcessor
from llm_evaluator import LLMEvaluator
from web_interface import app, start_background_updater
import threading

def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description='회의 평가 시스템')
    parser.add_argument('--audio_file', type=str, required=True, help='처리할 오디오 파일 경로')
    parser.add_argument('--meeting_topic', type=str, required=True, help='회의 주제')
    args = parser.parse_args()

    # 오디오 처리 스레드 시작
    audio_processor = AudioProcessor(args.audio_file)
    audio_thread = threading.Thread(target=audio_processor.run, daemon=True)
    audio_thread.start()

    # LLM 평가 스레드 시작
    llm_evaluator = LLMEvaluator(meeting_topic=args.meeting_topic)
    llm_thread = threading.Thread(target=llm_evaluator.run, daemon=True)
    llm_thread.start()

    # 웹 인터페이스 시작
    start_background_updater()
    app.run(debug=False, use_reloader=False, port=8080)

if __name__ == '__main__':
    main() 