# Training Configuration

## Hardware

- GPU: NVIDIA GeForce RTX 3090 24GB
- Python: 3.10
- PyTorch: 2.5.1+cu121
- Transformers: 4.57.6

## Model

- Hidden Size: 768
- Transformer Layers: 8
- Dense Model
- Model Parameters: approximately 63.91M

## Pretraining

- Epochs: 1
- Batch Size: 8
- Gradient Accumulation: 4
- Max Sequence Length: 340
- Learning Rate: 5e-4
- Precision: BF16
- Initialization: Random Initialization

## Full SFT

- Epochs: 1
- Batch Size: 4
- Gradient Accumulation: 4
- Max Sequence Length: 512
- Learning Rate: 1e-5
- Precision: BF16
- Initialization: Pretrained Model

## LoRA

- Epochs: 1
- Training Samples: 2000
- Batch Size: 4
- Gradient Accumulation: 4
- Max Sequence Length: 340
- LoRA Rank: 8
- LoRA Alpha: 16
- Learning Rate: 1e-4
- Precision: BF16
- Base Model: Full SFT

Note:
The LoRA subset was sampled from the SFT dataset already
used during Full SFT. Therefore, this experiment is an
engineering validation of continued parameter-efficient
fine-tuning, not an independent generalization experiment.

## Deployment

- FastAPI: Port 8998
- Streamlit: Port 8501
- API: /v1/chat/completions
- Streaming: SSE
- Base Model: full_sft_768.pth
- LoRA Adapter: lora_pipeline_768.pth
