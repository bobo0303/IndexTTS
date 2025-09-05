# IndexTTS API Server

An Industrial-Level Controllable and Efficient Zero-Shot Text-To-Speech System with Audio Preprocessing Capabilities.

## 🚀 Features

- **Text-to-Speech (TTS)**: High-quality voice synthesis using IndexTTS models
- **Audio Preprocessing**: Advanced denoising and dereverberation capabilities
- **Multiple Model Support**: Switch between different TTS and preprocessing models
- **RESTful API**: Easy-to-use FastAPI-based web service
- **Real-time Processing**: Optimized for low-latency audio generation
- **Voice Cloning**: Generate speech with custom voice characteristics using audio prompts
- **Automatic Cleanup**: Smart file management with automatic deletion of old files

## 🏗️ Architecture

```
├── api/                    # Core API modules
│   ├── model.py           # TTS model handler
│   ├── threading_api.py   # Threading and processing logic
│   ├── uvr5_model.py     # Audio preprocessing model handler
│   └── indextts/         # IndexTTS core implementation
├── models/               # Model files storage
│   ├── IndexTTS/        # TTS model files
│   ├── IndexTTS-1.5/    # Updated TTS model
│   └── *.pth           # Preprocessing model weights
├── audio/              # Audio files (input/output)
├── logs/               # Application logs
└── main.py            # FastAPI application entry point
```

## 📋 Requirements

- Python 3.10+
- CUDA-compatible GPU (recommended)
- 8GB+ GPU memory for optimal performance

## 🛠️ Installation

### 1. Clone the Repository
```bash
git clone <repository-url>
cd index-tts
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Download Models
Place the following model files in the `models/` directory:
- **TTS Models**: IndexTTS/ and IndexTTS-1.5/ folders
- **Denoising Models**: HP2_all_vocals.pth, HP3_all_vocals.pth, HP5_only_main_vocal.pth
- **Dereverberation Models**: VR-DeEcho*.pth files

## 🚀 Usage

### Start the Server
```bash
python main.py
```
The server will start on `http://0.0.0.0:80` by default.

### Docker Deployment
```bash
docker build -t indextts .
docker run -p 80:80 indextts
```

## 📖 API Documentation

### Health Check
```http
GET /
```
Basic health check endpoint.

### Model Management

#### Get Current TTS Model
```http
GET /get_current_tts_model
```

#### List Available Models
```http
GET /list_optional_items
```

#### Change TTS Model
```http
POST /change_tts_model
Content-Type: application/json

{
    "model_name": "indextts"
}
```

#### Change Preprocessing Model
```http
POST /change_preprocess_model
Content-Type: application/json

{
    "model_name": "hp5"
}
```

### Audio Generation

#### Generate Speech
```http
POST /generate_audio
Content-Type: multipart/form-data

Parameters:
- audio_prompt: Audio file (WAV/MP3) for voice cloning
- text_data: Text to synthesize
- quality_first: Boolean (default: true)
- max_text_tokens_per_sentence: Integer (default: 100)
- sentences_bucket_max_size: Integer (default: 4)
```

### Audio Preprocessing

#### Process Audio
```http
POST /preprocess_audio
Content-Type: multipart/form-data

Parameters:
- audio_file: Input audio file (WAV/MP3)
- denoise: Boolean (default: true) - Enable vocal separation
- dereverb: Boolean (default: false) - Enable dereverberation
```

## 🎯 Available Models

### TTS Models
- `indextts` - Default high-quality TTS model (https://huggingface.co/IndexTeam/Index-TTS/tree/main)
- `indextts-1.5` - Enhanced version with improved quality (https://huggingface.co/IndexTeam/IndexTTS-1.5/tree/main)


### Denoising Models (Vocal Separation)
- `hp2` - High-performance model for all vocals 
- `hp3` - Balanced performance model
- `hp5` - Optimized for main vocal extraction (default)
(https://huggingface.co/kevinwang676/GPT-SoVITS-v4/tree/main/tools/uvr5/uvr5_weights)

### Dereverberation Models
- `vr_deechoaggressive` - Aggressive echo removal (default)
- `vr_deechonormal` - Balanced echo removal
- `vr_deechodereverb` - Combined deecho and dereverb
(https://huggingface.co/kevinwang676/GPT-SoVITS-v4/tree/main/tools/uvr5/uvr5_weights)

## ⚡ Performance Features

- **Threading Support**: Concurrent processing with timeout management
- **Memory Optimization**: Efficient model loading and unloading
- **File Management**: Automatic cleanup of temporary files
- **Quality Control**: Configurable quality vs. speed trade-offs
- **Real-time Factor (RTF)**: Performance monitoring and reporting

## 🔧 Configuration

### Environment Variables
- `PORT`: Server port (default: 80)

### Timeout Settings
- TTS Generation: Configurable via `UPLINIT_TIME`
- Audio Preprocessing: Configurable via `UVR5_UPROCESS_TIME`

## 📝 Logging

The application provides comprehensive logging:
- **File Logging**: Rotated logs in `logs/app.log`
- **Console Logging**: Real-time status updates
- **Performance Metrics**: RTF and processing time tracking

## 🔄 File Management

- **Automatic Cleanup**: Files older than 24 hours are automatically deleted
- **Preserved Files**: `test.wav` is always preserved
- **Timestamped Output**: All generated files include timestamps

## 🐛 Error Handling

The API provides detailed error responses:
- **Format Validation**: Checks for supported audio formats
- **Model Status**: Validates model loading state
- **Timeout Management**: Handles processing timeouts gracefully
- **Resource Cleanup**: Ensures temporary files are cleaned up

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the Apache-2.0 License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- IndexTTS team for the core TTS technology
- UVR5 project for audio preprocessing capabilities
- FastAPI team for the excellent web framework

## 📞 Support

For issues and questions:
1. Check the logs in `logs/app.log`
2. Verify model files are properly placed
3. Ensure sufficient GPU memory is available
4. Check network connectivity for API endpoints