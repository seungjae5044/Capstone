# Real-time Meeting Evaluation System Setup

## Prerequisites

1. **Anaconda/Miniconda** installed on macOS
2. **Python 3.9+**
3. **Microphone access** for audio input

## Installation Steps

### 1. Set up Conda Environments

The system requires three separate conda environments:

```bash
# Create diart environment (for speech processing)
conda create -n diart python=3.9
conda activate diart
pip install diart[inference] openai-whisper sounddevice

# Create llm environment (for Korean-Bllossom model)
conda create -n llm python=3.9  
conda activate llm
pip install torch torchvision torchaudio
pip install transformers coremltools huggingface_hub

# Create interface environment (for web interface)
conda create -n interface python=3.9
conda activate interface
pip install -r project/interface_process/requirements.txt
pip install reportlab
```

### 2. Download Korean-Bllossom Model

```bash
conda activate llm
python -c "
from transformers import AutoTokenizer, AutoModelForCausalLM
model_name = 'Bllossom/llama-3.2-Korean-Bllossom-3B'
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)
print('Model downloaded successfully')
"
```

### 3. Convert to CoreML (Optional)

```bash
conda activate llm
# Add CoreML conversion script here
# This step converts the model for optimized inference on Apple Silicon
```

## Running the System

### Quick Start

```bash
cd project
python main.py
```

This will:
1. Start all three processes automatically
2. Launch the web interface at http://localhost:5000
3. Begin listening for audio input

### Manual Process Control

If you prefer to run processes individually:

```bash
# Terminal 1: LLM Process
conda activate llm
cd project
python llm_process/llm_evaluator.py

# Terminal 2: DIART Process  
conda activate diart
cd project
python diart_process/diart_processor.py

# Terminal 3: Web Interface
conda activate interface
cd project
python interface_process/app.py
```

## Usage Instructions

1. **Open Web Interface**: Navigate to http://localhost:8001
2. **Setup Meeting**: 
   - Enter meeting topic
   - Add participant names (comma-separated)
3. **Start Meeting**: Click "Start Meeting" button
4. **Begin Speaking**: The system will automatically:
   - Transcribe speech in real-time
   - Identify different speakers
   - Evaluate sentences for topic relevance and novelty
   - Display live scores and transcriptions
5. **End Meeting**: Click "End Meeting" to generate PDF report

## Features

### Real-time Processing
- **Speech-to-Text**: Uses OpenAI Whisper for accurate transcription
- **Speaker Diarization**: Identifies and separates different speakers
- **Live Evaluation**: Korean-Bllossom LLM evaluates each sentence

### Evaluation Metrics
- **Topic Relevance (1-10)**: How well sentences relate to meeting topic
- **Novelty (1-10)**: How original the content is compared to previous discussion
- **Contribution %**: Speaking time distribution among participants

### Web Interface
- **Live Transcription**: Real-time colored text for each speaker
- **Score Dashboard**: Live updating participant scores
- **Visual Charts**: Radar charts and contribution pie charts
- **PDF Reports**: Comprehensive meeting analysis

## Troubleshooting

### Common Issues

1. **Conda environments not found**
   ```bash
   conda env list  # Check existing environments
   # Recreate missing environments as needed
   ```

2. **Audio input not working**
   - Check microphone permissions in System Preferences
   - Test with: `python -c "import sounddevice; print(sounddevice.query_devices())"`

3. **Model loading errors**
   - Ensure Korean-Bllossom model is downloaded
   - Check available disk space (model is ~6GB)

4. **Web interface not loading**
   - Check if port 8001 is available
   - Try different port: `python app.py --port 8002`

### Performance Optimization

1. **For Apple Silicon Macs**:
   - Use CoreML optimized models
   - Enable GPU acceleration for Whisper

2. **Memory Management**:
   - Close unused applications
   - Monitor RAM usage during long meetings

3. **Audio Quality**:
   - Use external microphone for better accuracy
   - Minimize background noise

## File Structure

```
project/
├── main.py                     # Main launcher
├── setup_instructions.md       # This file
├── diart_process/
│   └── diart_processor.py      # Speech processing
├── llm_process/
│   └── llm_evaluator.py        # Sentence evaluation
├── interface_process/
│   ├── app.py                  # Web server
│   ├── templates/index.html    # Web interface
│   └── requirements.txt        # Dependencies
└── shared/
    ├── communication.py        # Inter-process communication
    └── report_generator.py     # PDF generation
```

## System Requirements

### Minimum
- macOS Big Sur (11.0) or later
- 8GB RAM
- 10GB free disk space
- Built-in microphone

### Recommended  
- macOS Monterey (12.0) or later
- 16GB RAM
- 20GB free disk space
- External USB microphone
- Apple Silicon processor (M1/M2/M3)