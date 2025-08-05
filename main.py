#!/usr/bin/env python3
"""
Dr. Dx - Main Application
Entry point for the medical AI assistant
"""

import sys
import subprocess
import time
from pathlib import Path

def check_ollama():
    """Check if Ollama is running"""
    try:
        result = subprocess.run(
            ["ollama", "list"],
            capture_output=True,
            text=True,
            timeout=3
        )
        return result.returncode == 0
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return False

def start_ollama():
    """Start Ollama service"""
    print("Starting Ollama service...")
    subprocess.Popen(
        ["ollama", "serve"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )
    time.sleep(3)  # Wait for service to start

def main():
    """Main entry point"""
    
    print("="*60)
    print("🔬 Dr. Dx - Biomedical AI Assistant")
    print("="*60)
    
    # Check Ollama
    if not check_ollama():
        print("⚠️  Ollama not running. Starting it...")
        start_ollama()
        
        if not check_ollama():
            print("❌ Failed to start Ollama")
            print("Please install: curl -fsSL https://ollama.com/install.sh | sh")
            sys.exit(1)
    
    print("✅ Ollama backend connected")
    
    # Import and launch interface
    try:
        from web_interface import WebInterface
        ui = WebInterface()
        ui.launch(port=7860, share=False)
    except KeyboardInterrupt:
        print("\n\n👋 Shutting down Dr. Dx...")
    except Exception as e:
        print(f"❌ Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
