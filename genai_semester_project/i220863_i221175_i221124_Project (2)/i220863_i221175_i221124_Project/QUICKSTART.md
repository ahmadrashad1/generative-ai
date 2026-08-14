# 🚀 Quick Start Guide - OpenMoji Icon Generator

Get up and running in 5 minutes!

## Prerequisites

- **Python 3.9+** (for local development)
- **GPU** (recommended: 8GB VRAM) or CPU (slower)
- **Trained Model**: `OpenMoji_LoRA_model/pytorch_lora_weights.safetensors`

## Option 1: Fastest Setup (Docker Compose)

```bash
# One command to run everything
docker-compose up -d

# Open http://localhost in your browser
# Access API at http://localhost:8000
```

✅ Fully working in 2 minutes!

---

## Option 2: Local Development

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Start the API Server
```bash
python app.py
```

You should see:
```
╔════════════════════════════════════════════════════════════╗
║       OpenMoji Icon Generator API                          ║
║       Device: CUDA                                         ║
║       http://localhost:8000                                ║
║       Docs: http://localhost:8000/docs                     ║
╚════════════════════════════════════════════════════════════╝
```

### Step 3: Open the Frontend

**Option A**: Serve the HTML file
```bash
# Using Python's built-in server
python -m http.server 8080

# Then visit http://localhost:8080
```

**Option B**: Direct access
```bash
# Just open the file in your browser
# Note: Some browsers block local AJAX requests, use a server
```

---

## Option 3: Using Quick Start Script

```bash
# Interactive setup
python quickstart.py

# Or specific mode
python quickstart.py --mode local
python quickstart.py --mode docker
python quickstart.py --mode compose

# With custom port
python quickstart.py --port 9000
```

---

## Testing the API

### Test Health Check
```bash
curl http://localhost:8000/health
```

Expected response:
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

### Generate Your First Icon
```bash
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "smiling face with heart eyes",
    "num_images": 1,
    "guidance_scale": 7.5,
    "num_inference_steps": 30
  }'
```

---

## Using the Web Interface

1. **Go to**: http://localhost:8000 (or http://localhost if using Docker Compose)

2. **Describe Your Icon**: 
   - Example: "smiling face with rosy cheeks"
   - Be specific and descriptive!

3. **Adjust Parameters**:
   - **Variations**: How many icons to generate
   - **Quality/Adherence**: How closely to follow your description
   - **Generation Quality**: Number of steps (higher = better but slower)

4. **Click "Generate Icon"** ✨

5. **Download** your generated icons!

---

## Common Issues & Solutions

### Issue: "Connection refused" or "No response"
**Solution**: 
- Make sure API is running: `curl http://localhost:8000/health`
- Check port 8000 is not blocked by firewall
- Verify no other app is using port 8000

### Issue: "Model not found"
**Solution**:
- Ensure `OpenMoji_LoRA_model/pytorch_lora_weights.safetensors` exists
- Update the model path in `app.py` if needed

### Issue: Out of Memory (OOM) Error
**Solution**:
- Reduce `inference_steps` in UI (try 15-20 instead of 30)
- Reduce `num_images` (only generate 1 at a time)
- Use CPU mode: Set `DEVICE = "cpu"` in `app.py`

### Issue: Slow Generation
**Solution**:
- GPU recommended: Check `nvidia-smi` to verify GPU usage
- Reduce inference steps for speed
- Use lower guidance scale (5.0 instead of 7.5)

### Issue: CUDA not found
**Solution**:
- Install NVIDIA GPU drivers
- Install CUDA 11.8+
- Reinstall PyTorch: `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118`

---

## Docker Issues

### Image won't build
```bash
# Clean and rebuild
docker system prune
docker-compose down -v
docker-compose up --build
```

### GPU not available in Docker
```bash
# Install NVIDIA Container Runtime
# Then restart Docker daemon
sudo systemctl restart docker

# Test GPU access
docker run --gpus all nvidia/cuda:11.8.0-runtime-ubuntu22.04 nvidia-smi
```

### Port already in use
```bash
# Use different port
docker-compose -f docker-compose.yml up -d -p 9000:8000
```

---

## Performance Tips

### For Better Quality Icons
- Increase `Inference Steps` to 40-50
- Set `Guidance Scale` to 8-10
- Use specific, descriptive prompts

### For Faster Generation
- Decrease `Inference Steps` to 10-15
- Set `Guidance Scale` to 5-7
- Use shorter, simpler prompts

### For GPU Memory Optimization
- Generate one icon at a time (num_images = 1)
- Use inference steps = 20-30
- Enable attention slicing in config (trades speed for memory)

---

## API Endpoints Reference

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/` | GET | API info |
| `/health` | GET | System status |
| `/generate` | POST | Create icons |
| `/history` | GET | View generation history |
| `/stats` | GET | Statistics |
| `/docs` | GET | Interactive documentation |

---

## Configuration Files

### `.env` (Optional)
Copy `.env.example` to `.env` and customize:
```bash
cp .env.example .env
# Edit .env with your settings
```

### `app.py` (Backend Config)
Edit the `CONFIG` dictionary for:
- Model paths
- Default generation parameters
- Timeout settings
- Device selection

### `index.html` (Frontend Config)
Edit the `API_BASE_URL` constant for custom API location:
```javascript
const API_BASE_URL = 'http://your-api-url:8000';
```

---

## Production Deployment

### Using Docker Compose (Recommended)
```bash
docker-compose up -d
# Access at http://your-domain

# View logs
docker-compose logs -f openmoji-api
```

### Using Kubernetes
```bash
# Create deployment
kubectl create -f kubernetes/deployment.yaml

# Expose service
kubectl expose deployment openmoji-api --type=LoadBalancer --port=80 --target-port=8000
```

### Using Systemd (Linux)
Create `/etc/systemd/system/openmoji.service`:
```ini
[Unit]
Description=OpenMoji Icon Generator
After=network.target

[Service]
Type=simple
User=openmoji
WorkingDirectory=/path/to/openmoji
ExecStart=/usr/bin/python3 /path/to/openmoji/app.py
Restart=always

[Install]
WantedBy=multi-user.target
```

Then:
```bash
sudo systemctl enable openmoji
sudo systemctl start openmoji
```

---

## Monitoring

### Check API Status
```bash
curl http://localhost:8000/health | jq .
```

### View Statistics
```bash
curl http://localhost:8000/stats | jq .
```

### Monitor GPU (Nvidia)
```bash
nvidia-smi                    # One-time view
watch -n 1 nvidia-smi         # Continuous monitoring
nvidia-smi dmon               # Process-level metrics
```

### View Docker Logs
```bash
docker-compose logs -f openmoji-api
```

---

## Next Steps

1. ✅ **Basic Setup**: You've got the UI running
2. 📖 **Explore API**: Visit http://localhost:8000/docs for interactive docs
3. 🎨 **Create Icons**: Start generating your custom icons
4. 📊 **Fine-tune**: Adjust parameters for best results
5. 🚀 **Deploy**: Set up for production use

---

## Getting Help

### Documentation
- Full README: [README.md](README.md)
- API Docs: http://localhost:8000/docs
- Source Code: Check individual file comments

### Debugging
```bash
# Check Python version
python --version

# Check GPU
python -c "import torch; print(torch.cuda.is_available())"

# Check model
python -c "from pathlib import Path; print(Path('OpenMoji_LoRA_model/pytorch_lora_weights.safetensors').exists())"

# Test API
curl -v http://localhost:8000/health
```

---

## Command Cheat Sheet

```bash
# Start API (local)
python app.py

# Start with Docker
docker run --gpus all -p 8000:8000 openmoji-generator

# Start with Docker Compose
docker-compose up -d

# View API docs
open http://localhost:8000/docs

# Test health
curl http://localhost:8000/health

# Generate icon (curl)
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt":"happy face"}'

# View logs
docker-compose logs -f

# Stop services
docker-compose down

# Rebuild Docker image
docker-compose up --build
```

---

## That's It! 🎉

You now have a professional, production-ready icon generation system running!

**Next**: Start creating amazing icons with AI! 🎨✨
