# GPU-Accelerated Batch Image Processing Using CUDA

A CUDA C++ project that applies Sobel edge detection to multiple grayscale images in a directory. Each CUDA thread computes the edge magnitude for one pixel.

## Features
- CUDA Sobel edge-detection kernel
- 2D thread blocks (16 x 16)
- Batch processing of PGM images
- Command-line input and output directories
- CUDA API error checking and resource cleanup

## Requirements
- NVIDIA GPU with a supported CUDA runtime
- CUDA Toolkit and `nvcc`
- C++17-compatible compiler
- GNU Make

## Build
```bash
make
```

## Run
```bash
./build/sobel_batch dataset/input dataset/output
```

Or use the helper script:
```bash
chmod +x run.sh
./run.sh dataset/input dataset/output
```

The program reads ASCII grayscale PGM (P2) files from the input directory and writes edge maps named `<filename>_sobel.pgm` to the output directory.

## Project Layout
- `src/main.cu` — PGM input/output, CUDA kernel, and batch runner
- `dataset/input/` — sample grayscale PGM input
- `dataset/output/` — generated edge maps (created at runtime)
- `docs/project-report.md` — algorithm and implementation overview
- `results/` — location for genuine execution evidence
- `Makefile`, `run.sh` — build and run helpers

## Algorithm
The Sobel operator applies two 3 x 3 masks to estimate horizontal and vertical intensity gradients (`Gx` and `Gy`). The edge magnitude is calculated as `sqrt(Gx*Gx + Gy*Gy)` and clamped to the 0–255 grayscale range. Border pixels are set to zero.

## Current Status
Source code, build instructions, and sample input are committed. **GPU execution evidence and benchmark measurements are not yet included**; they should be added only after running on a CUDA-enabled machine.

## Input Format
Only ASCII grayscale PGM (P2) images are currently supported. Binary PGM (P5), JPEG, and PNG are not supported by this implementation.
