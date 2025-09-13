"""
MeetingProgram 설치 스크립트
"""
from setuptools import setup, find_packages
from pathlib import Path

# README 파일 읽기
this_directory = Path(__file__).parent
try:
    long_description = (this_directory / "README.md").read_text(encoding="utf-8")
except FileNotFoundError:
    long_description = "실시간 회의 평가 시스템 (Google Gemma-3-270M 기반)"

setup(
    name="meetingprogram",
    version="1.0.0",
    author="Meeting Evaluation Team",
    author_email="team@meetingprogram.com",
    description="실시간 회의 평가 시스템 (Google Gemma-3-270M 기반)",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/your-org/meetingprogram",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.11",
        "Topic :: Multimedia :: Sound/Audio :: Analysis",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Communications :: Conferencing",
    ],
    python_requires=">=3.11",
    install_requires=[
        # Core dependencies
        "transformers>=4.49.0",
        "torch>=2.0.0",
        "torchaudio>=2.0.0",
        "numpy>=1.24.0,<2.0.0",

        # Audio processing
        "sounddevice>=0.4.6",
        "faster-whisper>=1.0.0",
        "pyannote.audio>=3.1.1",
        "diart>=0.9.0",

        # Web interface
        "fastapi>=0.100.0",
        "uvicorn[standard]>=0.23.0",
        "websockets>=11.0.0",

        # Utilities
        "rich>=13.7.0",
        "pydantic>=2.0.0",
        "click>=8.1.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "black>=23.0.0",
            "isort>=5.12.0",
            "flake8>=6.1.0",
        ],
        "full": [
            "reportlab>=4.0.0",
            "matplotlib>=3.7.0",
            "seaborn>=0.12.0",
            "pandas>=2.0.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "meetingprogram=core.app:main",
        ],
    },
    include_package_data=True,
    zip_safe=False,
)