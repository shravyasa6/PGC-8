# Experiment 8: Mixed Precision Training – FP32 vs. Automatic Mixed Precision (AMP)

## 1. Introduction

This experiment studies the performance benefits of Automatic Mixed Precision (AMP) compared with standard FP32 training on an NVIDIA GeForce RTX 5060 Ti GPU.

A four-layer Convolutional Neural Network (CNN) is trained on the CIFAR-10 dataset using two precision modes:

- **FP32:** Standard 32-bit floating-point training.
- **AMP:** Mixed precision training using `torch.autocast` and `torch.amp.GradScaler`.

The experiment evaluates different batch sizes ranging from 32 to 4096 over five epochs per run. Training time, GPU memory consumption, and classification accuracy are recorded to understand the impact of mixed precision.

## 2. Objectives

- Implement a CNN using PyTorch.
- Train the network using standard FP32 precision.
- Apply Automatic Mixed Precision using FP16 computations.
- Understand the role of `torch.autocast` and `GradScaler`.
- Compare training performance across different batch sizes.
- Measure GPU memory consumption and epoch execution time.
- Evaluate classification accuracy under both precision modes.
- Generate performance charts to visualize the results.

## 3. Understanding Mixed Precision Training

### 3.1 FP32 Training

FP32 represents floating-point numbers using 32 bits.

It provides standard numerical precision but requires more memory for storing activations and intermediate tensors.

### 3.2 Automatic Mixed Precision (AMP)

AMP combines FP16 and FP32 calculations to improve GPU efficiency.

Using `torch.autocast`, suitable operations such as convolutions and matrix multiplications can execute using FP16.

This reduces memory requirements and enables faster computation using GPU Tensor Cores.

### 3.3 Gradient Scaling

`torch.amp.GradScaler` dynamically scales the loss before backpropagation.

This helps prevent small FP16 gradients from underflowing to zero. Gradients are unscaled before the optimizer updates the model parameters.

### 3.4 Batch Size

Batch size determines how many training samples are processed together.

Larger batches can improve GPU utilization, but they also require more memory for activations and intermediate calculations.

## 4. System and Software Configuration

| Parameter | Configuration |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Ti |
| GPU Memory | 16 GB (16,311 MiB) |
| CUDA Architecture | Compute Capability 12.0 (sm_120) |
| Framework | PyTorch with CUDA |
| Dataset | CIFAR-10 |
| Training Images | 50,000 |
| Testing Images | 10,000 |
| Image Dimensions | 3 × 32 × 32 |
| Model | Four-layer CNN |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Epochs | 5 per run |
| Batch Sizes | 32, 64, 128, 256, 512, 1024, 2048, 4096 |

### CNN Architecture

The model consists of:

- Four convolutional layers.
- Batch Normalization.
- ReLU activation.
- Adaptive Average Pooling.
- A final fully connected layer with 10 output classes.

Channel progression:

`64 → 128 → 256 → 256`

The final layer uses `Linear(256, 10)` for CIFAR-10 classification.

## 5. Repository Structure

```text
Experiment_8/
│
├── data/
│   └── results.csv
│
├── docs/
│   └── Experiment8_Mixed_Precision_Lab_Manual.pdf
│
├── images/
│   ├── 01_lab_common_setup.png
│   ├── 02_step2_fp32_batch128.png
│   ├── 03_step3_see_autocast.png
│   ├── 04_step3_amp_batch128.png
│   ├── 05_step4_sweep_fp32_32_to_256.png
│   ├── 06_step4_sweep_amp_32_to_256.png
│   ├── 07_step4_sweep_512_to_2048.png
│   ├── 08_step4_sweep_4096.png
│   ├── 09_step4_sweep_8192_attempt.png
│   ├── 10_step5_compare_table.png
│   ├── 11_step5_compare_improvements.png
│   ├── comparison.jpg
│   ├── performance_comparison_dashboard.png
│   ├── amp_speedup_and_memory_savings.png
│   └── batch_scaling_time_and_memory.png
│
├── scripts/
│   └── generate_charts.py
│
├── src/
│   ├── lab_common.py
│   ├── step0_check.py
│   ├── step2_fp32.py
│   ├── step3_amp.py
│   ├── step3_see_autocast.py
│   ├── step4_batch_sweep.py
│   └── step5_compare.py
│
├── .gitignore
└── README.md
```

### Description of Important Files

| File | Purpose |
|---|---|
| `src/lab_common.py` | Shared dataset loading, CNN model, training functions, and CSV logging |
| `src/step0_check.py` | Checks CUDA availability, GPU details, and VRAM |
| `src/step2_fp32.py` | Runs the FP32 baseline |
| `src/step3_see_autocast.py` | Verifies autocast data types |
| `src/step3_amp.py` | Runs AMP training |
| `src/step4_batch_sweep.py` | Executes batch-size experiments |
| `src/step5_compare.py` | Compares FP32 and AMP results |
| `scripts/generate_charts.py` | Generates performance visualizations |
| `data/results.csv` | Stores recorded experimental measurements |
| `docs/` | Contains the official lab manual |

## 6. Execution and Experimental Evidence

### 6.1 Environment Setup

The shared training module was initialized and the CIFAR-10 dataset was loaded directly onto the NVIDIA GeForce RTX 5060 Ti.

The dataset contained 50,000 training images and 10,000 testing images.

### 6.2 FP32 Baseline – Batch Size 128

The standard FP32 training script was executed first.

| Metric | Result |
|---|---:|
| Average Epoch Time | 6.25 s |
| Total Training Time | 48.80 s |
| Test Accuracy | 63.97% |
| Peak GPU Memory | 4,958 MB |

### 6.3 Autocast Verification

The autocast test confirmed:

- Model weights dtype: `torch.float32`
- Output computation dtype: `torch.float16`

This demonstrates that mixed precision can perform selected computations in FP16 while maintaining FP32 model weights.

### 6.4 AMP Training – Batch Size 128

The AMP implementation was executed using `torch.autocast` and `torch.amp.GradScaler`.

| Metric | Result |
|---|---:|
| Average Epoch Time | 3.57 s |
| Total Training Time | 32.39 s |
| Test Accuracy | 66.45% |
| Peak GPU Memory | 2,159 MB |

### 6.5 Batch Size Experiments

Both FP32 and AMP implementations were evaluated across eight batch sizes.

An additional batch-size 8192 attempt was recorded as supplementary execution evidence.

## 7. Experimental Results

### 7.1 FP32 vs. AMP – Batch Size 128

| Metric | FP32 | AMP | Improvement |
|---|---:|---:|---:|
| Average Epoch Time | 6.25 s | 3.57 s | 1.75× faster |
| Total Training Time | 48.80 s | 32.39 s | 33.6% lower |
| Test Accuracy | 63.97% | 66.45% | +2.48 pp |
| Peak GPU Memory | 4,958 MB | 2,159 MB | 56.45% lower |

### 7.2 Complete Batch Size Comparison

| Batch Size | FP32 Epoch (s) | FP32 Total (s) | FP32 Memory (MB) | FP32 Accuracy | AMP Epoch (s) | AMP Total (s) | AMP Memory (MB) | AMP Accuracy | Speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 5.13 | 27.23 | 4955 | 75.39% | 6.05 | 32.78 | 2094 | 76.80% | 0.85× |
| 64 | 5.42 | 28.54 | 1017 | 73.69% | 3.88 | 20.66 | 769 | 72.14% | 1.40× |
| 128 | 5.84 | 29.85 | 1018 | 66.20% | 3.57 | 20.48 | 769 | 66.48% | 1.64× |
| 256 | 6.08 | 31.00 | 1511 | 65.14% | 3.62 | 19.58 | 769 | 60.85% | 1.68× |
| 512 | 6.06 | 33.23 | 4960 | 55.66% | 3.58 | 21.42 | 2098 | 51.27% | 1.69× |
| 1024 | 6.07 | 34.45 | 5264 | 66.92% | 3.58 | 21.97 | 2396 | 66.93% | 1.70× |
| 2048 | 6.08 | 34.72 | 10524 | 54.52% | 3.54 | 20.74 | 4783 | 54.83% | 1.72× |
| 4096 | 41.01 | 214.15 | 13254 | 56.34% | 3.54 | 24.99 | 9555 | 56.68% | 11.58× |

### 7.3 Memory Savings

AMP reduced peak GPU memory usage across all tested batch sizes.

Examples:

- Batch 128: 24.46% memory saved.
- Batch 512: 57.70% memory saved.
- Batch 1024: 54.48% memory saved.
- Batch 2048: 54.55% memory saved.
- Batch 4096: 27.91% memory saved.

The largest memory reduction in the sweep was **57.70% at batch size 512**.

### 7.4 Largest Completed Batch Size

| Precision | Largest Completed Batch | Peak Memory | Average Epoch Time |
|---|---:|---:|---:|
| FP32 | 4096 | 13,254 MB | 41.01 s |
| AMP | 4096 | 9,555 MB | 3.54 s |

At batch size 4096, AMP avoided the severe slowdown observed with FP32.

## 8. Performance Visualizations

The generated charts provide a visual comparison of both training approaches.

The repository includes:

1. FP32 and AMP performance comparison.
2. Training-time comparison across batch sizes.
3. AMP speedup and memory savings.
4. Batch-size scaling behavior.
5. Final experimental comparison dashboard.

The execution screenshots also document environment setup, autocast verification, individual training runs, and batch-size experiments.

## 9. Discussion and Viva Questions

**1. Which provided a bigger performance benefit: AMP or increasing batch size?**

AMP provided the larger benefit. For example, at batch size 2048, FP32 took 6.08 seconds per epoch while AMP took 3.54 seconds, achieving 1.72× speedup.

**2. Why does accuracy remain comparable when FP16 is used?**

AMP maintains FP32 master weights and uses FP32 for numerically sensitive operations such as loss computation and BatchNorm statistics. This helps preserve training stability.

**3. What is the purpose of GradScaler?**

GradScaler scales the loss before backpropagation and unscales gradients before optimizer updates. This reduces the risk of FP16 gradient underflow.

**4. Why was AMP slower at batch size 32?**

A small batch provides less parallel work for the GPU. Kernel launch, casting, and GradScaler overhead can outweigh the benefits of mixed precision.

At batch size 32, AMP took 6.05 seconds per epoch compared with 5.13 seconds for FP32.

**5. How can AMP reduce cloud GPU costs?**

AMP can reduce the time needed to complete training.

At batch size 2048, total training time decreased from 34.72 seconds to 20.74 seconds, representing approximately 40.3% lower runtime.

At batch size 4096, it decreased from 214.15 seconds to 24.99 seconds.

## 10. Conclusion

This experiment compared standard FP32 training with Automatic Mixed Precision on a four-layer CNN using the CIFAR-10 dataset.

AMP improved training performance across most tested batch sizes and reduced GPU memory requirements by approximately 24.39% to 57.74%.

The most significant improvement occurred at batch size 4096, where AMP achieved an **11.58× speedup** compared with FP32.

The experiment also demonstrated how `torch.autocast` and `GradScaler` enable efficient mixed precision computation while retaining FP32 model weights and numerically sensitive operations.

Overall, mixed precision provides an effective approach to improving GPU training speed and memory efficiency.
