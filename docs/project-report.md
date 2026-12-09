# Project Report

## Objective
Implement Sobel edge detection in CUDA C++ and process a directory of grayscale images in one batch.

## Workflow
1. Read each ASCII PGM (P2) image on the CPU.
2. Allocate GPU buffers and copy pixel data to the device.
3. Launch a two-dimensional CUDA grid with 16 x 16 threads per block.
4. Compute horizontal and vertical Sobel gradients per pixel.
5. Copy the result back and save an edge-map PGM file.

## Concepts Demonstrated
- CUDA kernel execution and thread indexing
- Two-dimensional grid and block configuration
- Host-to-device and device-to-host memory transfers
- GPU memory allocation and release
- Batch processing through command-line arguments

## Limitations
- Supports ASCII grayscale PGM (P2) images only.
- Border pixels are set to zero.
- GPU execution logs and performance measurements must be added after a genuine run on a CUDA-enabled system.
