"""
MeetingEval - 실시간 회의 평가 시스템 설치 스크립트
"""
from setuptools import setup, find_packages
from pathlib import Path

# README 파일 읽기
this_directory = Path(__file__).parent
long_description = (this_directory / "README.md").read_text(encoding="utf-8")

setup(
    name="meetingeval",
    version="1.0.0",
    author="Meeting Evaluation Team",
    author_email="team@meetingeval.com",
    description="실시간 회의 평가 시스템 (Google Gemma-3-270M 기반)",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/your-org/meetingeval",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Multimedia :: Sound/Audio :: Analysis",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.9",
    install_requires=[
        # Core dependencies
        "numpy>=1.24.0,<2.0.0",
        "torch>=2.0.0",
        "torchaudio>=2.0.0",
        "sounddevice>=0.4.6",

        # Speech and Audio Processing
        "faster-whisper>=1.0.0",
        "pyannote.audio>=3.1.1",
        "diart>=0.9.0",

        # LLM and Local Model (Gemma-3-270M)
        "transformers>=4.40.0",
        "accelerate>=0.28.0",
        "sentencepiece>=0.1.99",
        "protobuf>=4.25.1",

        # Reactive Programming
        "rx>=3.2.0",

        # Utilities
        "rich>=13.7.0",
        "python-dotenv>=1.0.0",
        "pydantic>=2.0.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "black>=23.0.0",
            "isort>=5.12.0",
            "flake8>=6.1.0",
            "mypy>=1.0.0",
        ],
        "gpu": [
            "torch[cuda]>=2.0.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "meetingeval=meetingeval.app:main",
        ],
    },
    include_package_data=True,
    zip_safe=False,
)