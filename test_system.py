# Create test script file
#cat > test_system.py << 'EOF'
#!/usr/bin/env python3
"""Test Dr. Dx dependencies and Ollama connection"""

import sys
import subprocess
import requests

def test_dependencies():
    """Test Python package imports"""
    print("Testing Python dependencies...")
    
    try:
        import torch
        print(f"✅ PyTorch {torch.__version__}")
        if torch.cuda.is_available():
            print(f"✅ CUDA enabled: {torch.cuda.get_device_name(0)}")
        else:
            print("⚠️  CUDA not available")
    except ImportError as e:
        print(f"❌ PyTorch: {e}")
        return False
    
    try:
        import transformers
        print(f"✅ Transformers {transformers.__version__}")
    except ImportError as e:
        print(f"❌ Transformers: {e}")
        return False
    
    try:
        import gradio
        print(f"✅ Gradio {gradio.__version__}")
    except ImportError as e:
        print(f"❌ Gradio: {e}")
        return False
    
    return True

def test_ollama():
    """Test Ollama connectivity"""
    print("\nTesting Ollama connection...")
    
    try:
        response = requests.get("http://localhost:11434/api/tags")
        if response.status_code == 200:
            models = response.json().get("models", [])
            print(f"✅ Ollama connected")
            if models:
                print(f"✅ Available models: {[m['name'] for m in models]}")
            else:
                print("⚠️  No models found. Run: ollama pull mistral:7b-instruct")
            return True
        else:
            print(f"❌ Ollama API error: {response.status_code}")
            return False
    except requests.exceptions.ConnectionError:
        print("❌ Cannot connect to Ollama. Run: sudo systemctl start ollama")
        return False
    except Exception as e:
        print(f"❌ Ollama test failed: {e}")
        return False

if __name__ == "__main__":
    deps_ok = test_dependencies()
    ollama_ok = test_ollama()
    
    if deps_ok and ollama_ok:
        print
