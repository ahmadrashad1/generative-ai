# 🎨 OpenMoji Icon Generator - Professional UI

A production-ready, enterprise-grade application for generating custom icons using AI. This project combines a trained SDXL LoRA DreamBooth model with a modern, responsive web interface.

## ✨ Features

### 🎯 Core Capabilities
- **Text-to-Icon Generation**: Create custom icons from natural language descriptions
- **Real-time Preview**: See generated icons immediately
- **Batch Generation**: Generate multiple variations of the same icon
- **Quality Controls**: Fine-tune generation parameters for optimal results
- **Download Support**: Export icons in PNG format

### 🏗️ Architecture

#### Backend (FastAPI)
- **Modern async API** with FastAPI framework
- **Model Management**: Intelligent SDXL LoRA model loading and caching
- **GPU Optimization**: Automatic device detection (CUDA/CPU)
- **Memory Management**: Efficient VRAM usage with cleanup
- **Health Checks**: Continuous monitoring and status reporting
- **Generation History**: Track all generated icons and analytics
- **Error Handling**: Comprehensive error messages and recovery

#### Frontend (Modern HTML5)
- **Responsive Design**: Works seamlessly on desktop, tablet, and mobile
- **Dark Theme**: Eye-friendly interface with beautiful gradient styling
- **Real-time Status**: Live model status indicator
- **Interactive Controls**: Sliders for parameter tuning
- **Image Gallery**: Beautiful grid layout for generated icons
- **One-click Download**: Easy image export functionality

### 🚀 Deployment Options

#### Option 1: Local Development
```bash
# Install dependencies
pip install -r requirements.txt

# Run the API
python app.py

# Open in browser
# http://localhost:8000 (backend + interactive docs)
# Serve index.html from your web server
```

#### Option 2: Docker (Recommended)
```bash
# Build and run with Docker
docker build -t openmoji-generator .
docker run --gpus all -p 8000:8000 openmoji-generator

# Or use Docker Compose
docker-compose up --build
```

#### Option 3: Docker Compose with Nginx
```bash
# Full stack with reverse proxy
docker-compose up -d
# Access at http://localhost
```

## 📋 Requirements

### System Requirements
- **GPU**: NVIDIA GPU with CUDA 11.8+ (recommended) or CPU fallback
- **Memory**: 
  - GPU: 8GB+ VRAM recommended
  - CPU: 16GB+ RAM
- **Storage**: ~5GB for model files

### Python Requirements
- Python 3.9+
- See `requirements.txt` for dependencies

### Docker Requirements (Optional)
- Docker 20.10+
- Docker Compose 2.0+ (for full stack)
- NVIDIA Container Runtime (for GPU support)

## 🛠️ Installation

### 1. Clone and Setup
```bash
cd your-project-directory
```

### 2. Prepare Model
Place your trained SDXL LoRA model weights in:
```
./OpenMoji_LoRA_model/pytorch_lora_weights.safetensors
```

### 3. Install Dependencies
```bash
# Using pip
pip install -r requirements.txt

# Or using conda
conda create -n openmoji python=3.10
conda activate openmoji
pip install -r requirements.txt
```

### 4. Run the Application

**Development Mode:**
```bash
# Terminal 1: Start the API
python app.py

# Terminal 2: Serve the frontend (using Python's built-in server)
cd . && python -m http.server 8080
# Or use any web server (nginx, apache, etc.)
# Open http://localhost:8080
```

**Production Mode (Docker):**
```bash
docker-compose up -d
# Access at http://localhost
```

## 📖 API Documentation

### Base URL
```
http://localhost:8000
```

### Interactive API Docs
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

### Key Endpoints

#### Health Check
```bash
GET /health
```
Response:
```json
{
  "status": "ready",
  "model_loaded": true,
  "device": "CUDA",
  "memory_usage": {
    "allocated_gb": 4.25,
    "cached_gb": 5.12
  }
}
```

#### Generate Icons
```bash
POST /generate
Content-Type: application/json

{
  "prompt": "smiling face with heart eyes",
  "num_images": 1,
  "guidance_scale": 7.5,
  "num_inference_steps": 30,
  "seed": null
}
```

Response:
```json
{
  "success": true,
  "prompt": "smiling face with heart eyes",
  "images": ["base64_encoded_png_string..."],
  "num_images": 1,
  "generation_time": 12.45,
  "model_type": "SDXL LoRA DreamBooth",
  "device": "CUDA"
}
```

#### Get History
```bash
GET /history?limit=50
```

#### Get Statistics
```bash
GET /stats
```

## 🎮 User Interface Guide

### Parameters Explained

| Parameter | Range | Default | Description |
|-----------|-------|---------|-------------|
| **Prompt** | 1-500 chars | - | Icon description |
| **Number of Variations** | 1-4 | 1 | How many icons to generate |
| **Guidance Scale** | 1.0-20.0 | 7.5 | Higher = more adherence to description |
| **Inference Steps** | 10-50 | 30 | Higher = better quality but slower |

### Pro Tips
- 💡 **Be specific**: "smiling face with rosy cheeks" > "happy face"
- ⚡ **Speed vs Quality**: Lower steps (10-15) for quick drafts, higher steps (40-50) for final results
- 🎯 **Guidance Scale**: 5-8 for creative freedom, 8-12 for accuracy, 12+ for very strict adherence
- 🎨 **Batch generation**: Generate multiple variations to compare styles

## 🔧 Configuration

### Backend Configuration (app.py)
```python
CONFIG = {
    "MODEL_PATH": "./OpenMoji_LoRA_model",
    "BASE_MODEL": "stabilityai/stable-diffusion-xl-base-1.0",
    "VAE_MODEL": "madebyollin/sdxl-vae-fp16-fix",
    "DEVICE": "cuda" if torch.cuda.is_available() else "cpu",
    "DEFAULT_STEPS": 30,
    "DEFAULT_GUIDANCE_SCALE": 7.5,
    "MAX_IMAGES_PER_REQUEST": 4,
    "GENERATION_TIMEOUT": 120,
}
```

### Environment Variables
```bash
# .env file (optional)
TORCH_HOME=/path/to/cache
CUDA_VISIBLE_DEVICES=0
```

## 📦 Project Structure

```
.
├── app.py                          # FastAPI backend
├── index.html                      # Frontend UI
├── inference.py                    # Original inference script
├── requirements.txt                # Python dependencies
├── Dockerfile                      # Docker image definition
├── docker-compose.yml              # Multi-container setup
├── nginx.conf                      # Nginx configuration
├── train_dreambooth_lora_sdxl.py   # Training script
├── models/                         # Directory for model files
├── OpenMoji_LoRA_model/            # Trained model directory
│   └── pytorch_lora_weights.safetensors
└── README.md                       # This file
```

## 🚀 Performance Optimization

### GPU Optimization
- **Automatic Mixed Precision**: FP16 for faster inference
- **CUDA Memory Management**: Automatic cache cleanup
- **Batch Processing**: Efficient model memory usage

### Frontend Optimization
- **Base64 Encoding**: No additional file I/O
- **Responsive Images**: Optimized for all screen sizes
- **Lazy Loading**: Images load as needed
- **CSS Animations**: GPU-accelerated transitions

## 🔒 Security Considerations

- **Input Validation**: All prompts validated for length and content
- **Rate Limiting**: Implement via proxy (nginx, Cloudflare)
- **CORS**: Properly configured for production
- **File Upload Limits**: Maximum 100MB payload
- **Error Messages**: Non-revealing error responses in production

## 🐛 Troubleshooting

### Model Not Loading
```bash
# Check CUDA availability
python -c "import torch; print(torch.cuda.is_available())"

# Verify model path
ls -la OpenMoji_LoRA_model/pytorch_lora_weights.safetensors
```

### Out of Memory (OOM)
- Reduce `num_inference_steps` (default: 30 → try 15-20)
- Reduce `num_images` (default: 1 → already minimal)
- Use CPU fallback: Set `DEVICE = "cpu"` in config

### API Timeout
- Increase generation timeout in config
- Check GPU utilization: `nvidia-smi`
- Monitor memory: `nvidia-smi dmon`

### Frontend Not Connecting
- Ensure API is running: `curl http://localhost:8000/health`
- Check CORS settings in `app.py`
- Verify firewall rules allow port 8000
- Check browser console for detailed errors

## 📊 Monitoring

### Health Monitoring
```bash
# Continuous health check
watch -n 1 'curl -s http://localhost:8000/health | jq .'

# View generation statistics
curl http://localhost:8000/stats | jq .
```

### GPU Monitoring
```bash
# Real-time GPU stats
nvidia-smi dmon

# GPU memory tracker
watch -n 1 nvidia-smi
```

## 🎯 Advanced Usage

### Custom Model Fine-tuning
Refer to `train_dreambooth_lora_sdxl.py` for training on custom datasets.

### Integration with Other Apps
Use the FastAPI endpoints to integrate icon generation into your applications:

```python
import requests

response = requests.post(
    "http://localhost:8000/generate",
    json={
        "prompt": "your description here",
        "num_images": 1,
        "guidance_scale": 7.5,
        "num_inference_steps": 30
    }
)

icons = response.json()["images"]
```

## 📝 API Rate Limiting (Production)

For production deployments, add rate limiting via nginx:

```nginx
limit_req_zone $binary_remote_addr zone=api:10m rate=10r/m;

location /generate {
    limit_req zone=api burst=2 nodelay;
    proxy_pass http://api;
}
```

## 🤝 Contributing

This is a professional project combining:
- **SDXL LoRA DreamBooth**: Model training framework
- **FastAPI**: High-performance Python web framework
- **Diffusers**: State-of-the-art generative models
- **Modern HTML5/CSS3**: Professional UI/UX

## 📄 License

This project uses:
- Stable Diffusion XL (OpenRAIL License)
- HuggingFace Diffusers (Apache 2.0)
- FastAPI (MIT License)

## 🆘 Support

### Common Issues & Solutions

1. **CUDA Out of Memory**
   - Reduce inference steps
   - Reduce batch size
   - Use CPU mode

2. **Slow Generation on CPU**
   - Expected behavior - GPU recommended
   - Reduce inference steps to 10-15

3. **Model Download Issues**
   - Check internet connection
   - Increase HuggingFace timeout: `HF_HUB_DOWNLOAD_TIMEOUT=600`
   - Pre-download model: `huggingface-cli download stabilityai/stable-diffusion-xl-base-1.0`

## 📞 Version Info

- **API Version**: 1.0.0
- **Python**: 3.9+
- **PyTorch**: 2.1.0
- **SDXL**: Latest from Stability AI
- **PEFT**: 0.7.0+

---

**Built with ❤️ for professional icon generation**
#   d r e a m i c o n - s d x l - l o r a  
 