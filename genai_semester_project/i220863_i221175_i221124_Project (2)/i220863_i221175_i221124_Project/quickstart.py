#!/usr/bin/env python
"""
Quick Start Script for OpenMoji Icon Generator
Handles setup, validation, and launching the application
"""

import os
import sys
import argparse
import subprocess
import platform
import json
from pathlib import Path

# Color codes for terminal output
class Colors:
    HEADER = '\033[95m'
    OKBLUE = '\033[94m'
    OKCYAN = '\033[96m'
    OKGREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'

def print_header(text):
    print(f"\n{Colors.BOLD}{Colors.HEADER}{'='*60}")
    print(f"{text.center(60)}")
    print(f"{'='*60}{Colors.ENDC}\n")

def print_success(text):
    print(f"{Colors.OKGREEN}✓ {text}{Colors.ENDC}")

def print_error(text):
    print(f"{Colors.FAIL}✗ {text}{Colors.ENDC}")

def print_warning(text):
    print(f"{Colors.WARNING}⚠ {text}{Colors.ENDC}")

def print_info(text):
    print(f"{Colors.OKCYAN}ℹ {text}{Colors.ENDC}")

def check_python_version():
    """Verify Python version >= 3.9"""
    print_info(f"Checking Python version...")
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 9):
        print_error(f"Python 3.9+ required (you have {version.major}.{version.minor})")
        return False
    print_success(f"Python {version.major}.{version.minor}.{version.micro}")
    return True

def check_gpu():
    """Check for CUDA availability"""
    print_info(f"Checking GPU availability...")
    try:
        import torch
        if torch.cuda.is_available():
            print_success(f"CUDA available: {torch.cuda.get_device_name(0)}")
            print_success(f"CUDA Version: {torch.version.cuda}")
            return True
        else:
            print_warning("No CUDA detected - will use CPU (slower)")
            return False
    except Exception as e:
        print_warning(f"Could not check CUDA: {e}")
        return False

def check_model_files():
    """Verify model files exist"""
    print_info(f"Checking model files...")
    model_path = Path("OpenMoji_LoRA_model/pytorch_lora_weights.safetensors")
    
    if model_path.exists():
        size = model_path.stat().st_size / (1024**3)  # Size in GB
        print_success(f"Model found: {size:.2f}GB")
        return True
    else:
        print_warning(f"Model not found at {model_path}")
        print_info("Please ensure your trained model is placed in ./OpenMoji_LoRA_model/")
        return False

def install_dependencies():
    """Install Python dependencies"""
    print_info("Installing Python dependencies...")
    
    requirements_file = "requirements.txt"
    if not Path(requirements_file).exists():
        print_error(f"{requirements_file} not found")
        return False
    
    try:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-r", requirements_file]
        )
        print_success("Dependencies installed")
        return True
    except subprocess.CalledProcessError as e:
        print_error(f"Failed to install dependencies: {e}")
        return False

def start_api_server(host="0.0.0.0", port=8000):
    """Start the FastAPI server"""
    print_header("Starting API Server")
    print_info(f"API will be available at: http://localhost:{port}")
    print_info(f"Interactive API docs at: http://localhost:{port}/docs")
    print_info("Press Ctrl+C to stop the server\n")
    
    try:
        import uvicorn
        uvicorn.run(
            "app:app",
            host=host,
            port=port,
            log_level="info",
            reload=False
        )
    except KeyboardInterrupt:
        print_info("\nServer stopped")
    except Exception as e:
        print_error(f"Failed to start server: {e}")
        return False
    
    return True

def launch_browser(port=8000):
    """Open the frontend in browser"""
    print_info("Opening browser...")
    
    url = f"http://localhost:{port}"
    
    if platform.system() == "Darwin":  # macOS
        os.system(f"open {url}")
    elif platform.system() == "Windows":
        os.system(f"start {url}")
    elif platform.system() == "Linux":
        os.system(f"xdg-open {url}")
    else:
        print_warning(f"Could not open browser. Visit: {url}")

def docker_mode():
    """Setup and run in Docker"""
    print_header("Docker Mode")
    
    print_info("Checking Docker installation...")
    try:
        subprocess.check_call(["docker", "--version"], stdout=subprocess.DEVNULL)
        print_success("Docker found")
    except:
        print_error("Docker not installed. Install from: https://docker.com")
        return False
    
    print_info("Building Docker image...")
    try:
        subprocess.check_call(["docker", "build", "-t", "openmoji-generator", "."])
        print_success("Image built successfully")
    except subprocess.CalledProcessError:
        print_error("Failed to build Docker image")
        return False
    
    print_info("Starting Docker container...")
    print_info("GPU support: Use --gpus all flag for NVIDIA GPUs\n")
    
    try:
        subprocess.check_call([
            "docker", "run",
            "--gpus", "all",  # For GPU support
            "-p", "8000:8000",
            "-v", f"{Path('.').absolute()}/OpenMoji_LoRA_model:/app/OpenMoji_LoRA_model",
            "-it",
            "openmoji-generator"
        ])
    except subprocess.CalledProcessError:
        print_error("Failed to start Docker container")
        return False
    
    return True

def docker_compose_mode():
    """Setup and run with Docker Compose"""
    print_header("Docker Compose Mode (Full Stack)")
    
    print_info("Checking Docker Compose...")
    try:
        subprocess.check_call(["docker-compose", "--version"], stdout=subprocess.DEVNULL)
        print_success("Docker Compose found")
    except:
        print_error("Docker Compose not installed")
        return False
    
    print_info("Starting full stack...")
    print_info("Services: API (8000), Nginx (80)\n")
    
    try:
        subprocess.check_call(["docker-compose", "up", "--build"])
    except subprocess.CalledProcessError:
        print_error("Failed to start Docker Compose")
        return False
    
    return True

def main():
    parser = argparse.ArgumentParser(
        description="OpenMoji Icon Generator - Quick Start",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python quickstart.py                    # Interactive mode
  python quickstart.py --mode local       # Local development
  python quickstart.py --mode docker      # Docker mode
  python quickstart.py --mode compose     # Docker Compose
  python quickstart.py --no-browser       # Don't open browser
  python quickstart.py --port 9000        # Custom port
        """
    )
    
    parser.add_argument(
        "--mode",
        choices=["interactive", "local", "docker", "compose"],
        default="interactive",
        help="Launch mode"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port for API server (default: 8000)"
    )
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Host for API server (default: 0.0.0.0)"
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Don't open browser automatically"
    )
    parser.add_argument(
        "--skip-checks",
        action="store_true",
        help="Skip validation checks"
    )
    
    args = parser.parse_args()
    
    print_header("🎨 OpenMoji Icon Generator - Quick Start")
    
    # Initial checks
    if not args.skip_checks:
        if not check_python_version():
            return 1
        
        check_gpu()
        model_ok = check_model_files()
        
        if not model_ok:
            print_warning("Continuing without model validation...")
    
    # Mode selection
    if args.mode == "interactive":
        print("\nSelect launch mode:")
        print("1. Local (recommended for development)")
        print("2. Docker (recommended for production)")
        print("3. Docker Compose (full stack with Nginx)")
        choice = input("\nEnter choice (1-3): ").strip()
        
        if choice == "2":
            args.mode = "docker"
        elif choice == "3":
            args.mode = "compose"
        else:
            args.mode = "local"
    
    # Execute selected mode
    if args.mode == "docker":
        return 0 if docker_mode() else 1
    
    elif args.mode == "compose":
        return 0 if docker_compose_mode() else 1
    
    else:  # local mode
        print_header("Local Development Mode")
        
        # Install dependencies
        if not install_dependencies():
            return 1
        
        # Launch browser
        if not args.no_browser:
            import threading
            import time
            def delayed_browser():
                time.sleep(3)  # Wait for server to start
                launch_browser(args.port)
            
            thread = threading.Thread(target=delayed_browser, daemon=True)
            thread.start()
        
        # Start server
        return 0 if start_api_server(args.host, args.port) else 1

if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print(f"\n{Colors.WARNING}Setup cancelled{Colors.ENDC}")
        sys.exit(0)
    except Exception as e:
        print_error(f"Unexpected error: {e}")
        sys.exit(1)
