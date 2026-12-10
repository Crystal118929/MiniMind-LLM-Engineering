# MiniMind Inference Benchmark Report

## 1. Environment

- GPU: NVIDIA RTX 3090 24GB
- Python: 3.10.22
- PyTorch: 2.5.1+cu121
- Model: MiniMind Dense
- Hidden Size: 768
- Transformer Layers: 8
- Parameters: approximately 64M

## 2. Benchmark Configuration

- Input length: 52 tokens
- Maximum generation length: 128 tokens
- Warmup: 3 runs per model
- Measurement: 10 runs per model
- Decoding: Greedy
- KV Cache: Enabled
- Input format: Chat Template
- GPU: CUDA

## 3. Results

| Metric | Pretrain | Full SFT | Full SFT + LoRA |
|---|---:|---:|---:|
| Mean latency (s) | 1.2648 | 1.3060 | 1.4837 |
| Mean TTFT (ms) | 8.87 | 9.10 | 10.66 |
| Decode throughput (tokens/s) | 101.92 | 98.70 | 86.90 |
| Mean generated tokens | 128 | 128 | 128 |
| Peak allocated GPU memory (MB) | 147.16 | 148.16 | 148.54 |
| Total weight size (MB) | 131.31 | 131.31 | 131.70 |

## 4. Analysis

Under the tested configuration, Full SFT has slightly lower
decoding throughput than Pretrain.

The LoRA-integrated model has lower throughput than Full SFT,
indicating additional inference overhead in the current
implementation.

The LoRA adapter occupies approximately 0.39 MB, demonstrating
the storage efficiency of parameter-efficient fine-tuning.

## 5. Limitations

All measured runs reached the maximum generation length of
128 tokens without natural EOS termination.

Therefore, this benchmark evaluates fixed-length inference
throughput rather than complete-response generation quality.

Results are specific to the tested GPU, implementation,
input protocol and generation configuration.

## 6. Artifacts

- results/benchmark/benchmark_summary.json
- results/benchmark/benchmark_runs.csv
- results/figures/throughput.png
- results/figures/ttft.png
- results/figures/model_size.png
