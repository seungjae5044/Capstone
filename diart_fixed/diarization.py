import sys
import numpy as np
import soundfile as sf
from diart import SpeakerDiarization, SpeakerDiarizationConfig
from pyannote.core import Segment, Annotation
from rich.console import Console
from rich.table import Table

def load_audio(path, target_sample_rate=16000):
    """
    WAV 파일을 로드하여 (numpy float32 1D), 샘플레이트를 반환합니다.
    stereo인 경우 모노로 변환하고, 필요하면 resample하도록 구현할 수 있습니다.
    여기서는 단순히 원본 샘플레이트를 사용한다고 가정합니다.
    """
    data, sr = sf.read(path)
    # 모노로 만들기: stereo일 경우 좌우 채널 평균
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    # float32 타입으로 변환
    audio = data.astype(np.float32)
    return audio, sr

def run_diarization(audio, sample_rate, chunk_duration=3.0):
    """
    numpy 1D 오디오와 샘플레이트를 입력받아 Speaker Diarization을 수행하고,
    pyannote.core.Annotation 형태로 결과를 반환합니다.
    """
    # 1) SpeakerDiarizationConfig 생성
    chunk_size = int(sample_rate * chunk_duration)
    diar_config = SpeakerDiarizationConfig(
        duration=chunk_duration,
        chunk_size=chunk_size
    )

    # 2) 모델 로드
    diar_model = SpeakerDiarization(diar_config)

    # 3) diart가 내부적으로 요구하는 클래스 형태로 래핑 없이,
    #    numpy 1D array를 직접 리스트로 넘겨서 동작시키는 예시
    #    (버전마다 다를 수 있으므로, 필요하다면 위 예시처럼 _NumpyAudio를 복붙해서 사용)
    diar_result = diar_model([audio])  
    # diart v0.3~ 최신 버전은 [np.ndarray] 리스트를 바로 허용하기도 합니다.
    # 반환 형식이 (Annotation, 불필요 객체) 튜플 또는 Annotation 자체일 수 있으므로 분기
    if isinstance(diar_result, tuple):
        annotation = diar_result[0]
    elif isinstance(diar_result, list) and len(diar_result) > 0:
        annotation = diar_result[0]
    else:
        annotation = diar_result

    return annotation

def print_diarization(annotation: Annotation):
    """
    pyannote.core.Annotation 객체를 받아서, 구간(start,end)와 speaker 라벨을
    콘솔에 표 형태로 출력합니다.
    """
    console = Console()
    table = Table(title="Diarization Results", show_edge=True)
    table.add_column("Start (s)", justify="right")
    table.add_column("End (s)", justify="right")
    table.add_column("Speaker", justify="center")

    # Annotation: 각 세그멘트를 (Segment 시작, Segment 끝, 라벨) 리스트로 순회
    for segment, track, label in annotation.itertracks(yield_label=True):
        start, end = segment.start, segment.end
        table.add_row(f"{start:.2f}", f"{end:.2f}", f"{label}")

    console.print(table)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("사용법: python diarize_only.py <audio_path.wav> [chunk_duration_seconds]")
        sys.exit(1)

    audio_path = sys.argv[1]
    # 기본 청크 길이(초): 3.0초
    chunk_duration = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0

    # 1) 오디오 로드
    audio, sr = load_audio(audio_path)
    print(f"Loaded audio: {audio_path}")
    print(f"Sample rate: {sr} Hz, 총 길이: {len(audio)/sr:.2f} 초")

    # 2) Diarization 수행
    annotation = run_diarization(audio, sr, chunk_duration=chunk_duration)

    # 3) 결과 출력
    print_diarization(annotation)