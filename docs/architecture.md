# System Architecture

## Training Pipeline

Random Initialization
        |
        v
Pretraining
        |
        v
Pretrained Model
        |
        v
Full Supervised Fine-Tuning
        |
        v
Full SFT Model
        |
        v
LoRA Fine-Tuning
        |
        v
LoRA Adapter

## Deployment Architecture

Streamlit Web Client
        |
        v
HTTP / SSE
        |
        v
FastAPI OpenAI-Compatible API
        |
        v
MiniMind Inference Engine
        |
        v
Full SFT + LoRA Weights

## Endpoints

POST /v1/chat/completions

FastAPI Port: 8998
Streamlit Port: 8501
