#!/bin/bash

# Dr. Dx Launch Script

echo "🔬 Starting Dr. Dx System..."

# Activate virtual environment
source venv/bin/activate

# Export CUDA settings for RTX 3060 Ti
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

# Run the application
python main.py
