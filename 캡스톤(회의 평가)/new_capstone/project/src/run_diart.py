import argparse
from dotenv import load_dotenv
from audio_processor import AudioProcessor
import threading

def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description='회의 평가 시스템 - Diart 프로세스')
    parser.add_argument('--audio_file', type=str, required=True, help='처리할 오디오 파일 경로')
    args = parser.parse_args()

    # 오디오 처리 시작
    audio_processor = AudioProcessor(args.audio_file)
    audio_processor.run()

if __name__ == '__main__':
    main() 