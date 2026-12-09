#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

#define CUDA_CHECK(call)                                                     \
  do {                                                                       \
    cudaError_t error = (call);                                              \
    if (error != cudaSuccess) {                                              \
      throw std::runtime_error(cudaGetErrorString(error));                  \
    }                                                                        \
  } while (0)

struct Image {
  int width = 0;
  int height = 0;
  int max_value = 255;
  std::vector<unsigned char> pixels;
};

std::string NextToken(std::istream& input) {
  std::string token;
  char character;
  while (input.get(character)) {
    if (character == '#') {
      input.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
      continue;
    }
    if (!std::isspace(static_cast<unsigned char>(character))) {
      token += character;
      break;
    }
  }
  while (input.get(character)) {
    if (std::isspace(static_cast<unsigned char>(character))) break;
    token += character;
  }
  return token;
}

Image ReadPgm(const fs::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) throw std::runtime_error("Cannot open " + path.string());

  const std::string magic = NextToken(input);
  if (magic != "P2") {
    throw std::runtime_error("Only ASCII PGM (P2) is supported: " +
                             path.string());
  }

  Image image;
  image.width = std::stoi(NextToken(input));
  image.height = std::stoi(NextToken(input));
  image.max_value = std::stoi(NextToken(input));
  if (image.width <= 0 || image.height <= 0 || image.max_value <= 0 ||
      image.max_value > 255) {
    throw std::runtime_error("Invalid PGM dimensions or max value.");
  }

  const size_t count = static_cast<size_t>(image.width) * image.height;
  image.pixels.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    const std::string token = NextToken(input);
    if (token.empty()) throw std::runtime_error("PGM pixel data is incomplete.");
    const int value = std::stoi(token);
    if (value < 0 || value > image.max_value) {
      throw std::runtime_error("PGM pixel value is out of range.");
    }
    image.pixels.push_back(static_cast<unsigned char>(
        value * 255 / image.max_value));
  }
  return image;
}

void WritePgm(const fs::path& path, const Image& image,
              const std::vector<unsigned char>& pixels) {
  std::ofstream output(path);
  if (!output) throw std::runtime_error("Cannot write " + path.string());
  output << "P2\n" << image.width << " " << image.height << "\n255\n";
  for (int y = 0; y < image.height; ++y) {
    for (int x = 0; x < image.width; ++x) {
      output << static_cast<int>(pixels[y * image.width + x]) << " ";
    }
    output << "\n";
  }
}

__global__ void SobelKernel(const unsigned char* input,
                            unsigned char* output, int width, int height) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;

  if (x == 0 || y == 0 || x == width - 1 || y == height - 1) {
    output[y * width + x] = 0;
    return;
  }

  const int p = y * width + x;
  const int gx = -input[p - width - 1] + input[p - width + 1]
                 - 2 * input[p - 1] + 2 * input[p + 1]
                 - input[p + width - 1] + input[p + width + 1];
  const int gy = -input[p - width - 1] - 2 * input[p - width]
                 - input[p - width + 1] + input[p + width - 1]
                 + 2 * input[p + width] + input[p + width + 1];

  const float magnitude = sqrtf(static_cast<float>(gx * gx + gy * gy));
  output[p] = static_cast<unsigned char>(fminf(255.0f, magnitude));
}

void ProcessImage(const fs::path& input_path, const fs::path& output_path) {
  const Image image = ReadPgm(input_path);
  const size_t bytes = image.pixels.size() * sizeof(unsigned char);
  std::vector<unsigned char> result(image.pixels.size());
  unsigned char* device_input = nullptr;
  unsigned char* device_output = nullptr;

  CUDA_CHECK(cudaMalloc(&device_input, bytes));
  try {
    CUDA_CHECK(cudaMalloc(&device_output, bytes));
    CUDA_CHECK(cudaMemcpy(device_input, image.pixels.data(), bytes,
                          cudaMemcpyHostToDevice));

    const dim3 block(16, 16);
    const dim3 grid((image.width + block.x - 1) / block.x,
                    (image.height + block.y - 1) / block.y);
    SobelKernel<<<grid, block>>>(device_input, device_output,
                                 image.width, image.height);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result.data(), device_output, bytes,
                          cudaMemcpyDeviceToHost));
    WritePgm(output_path, image, result);
  } catch (...) {
    cudaFree(device_output);
    cudaFree(device_input);
    throw;
  }
  CUDA_CHECK(cudaFree(device_output));
  CUDA_CHECK(cudaFree(device_input));
  std::cout << "Processed: " << input_path.filename() << " -> "
            << output_path.filename() << "\n";
}

int main(int argc, char* argv[]) {
  if (argc != 3) {
    std::cerr << "Usage: " << argv[0]
              << " <input_directory> <output_directory>\n";
    return EXIT_FAILURE;
  }

  try {
    const fs::path input_dir(argv[1]);
    const fs::path output_dir(argv[2]);
    if (!fs::is_directory(input_dir)) {
      throw std::runtime_error("Input directory does not exist.");
    }
    fs::create_directories(output_dir);

    int processed = 0;
    for (const auto& entry : fs::directory_iterator(input_dir)) {
      if (!entry.is_regular_file() || entry.path().extension() != ".pgm") {
        continue;
      }
      const fs::path output_path =
          output_dir / (entry.path().stem().string() + "_sobel.pgm");
      ProcessImage(entry.path(), output_path);
      ++processed;
    }

    if (processed == 0) {
      std::cout << "No .pgm files found in " << input_dir << "\n";
    } else {
      std::cout << "Batch complete. Images processed: " << processed << "\n";
    }
  } catch (const std::exception& error) {
    std::cerr << "Error: " << error.what() << "\n";
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
