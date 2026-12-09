NVCC ?= nvcc
NVCCFLAGS ?= -O2 -std=c++17
TARGET := build/sobel_batch
SOURCE := src/main.cu

.PHONY: all clean
all: $(TARGET)

$(TARGET): $(SOURCE)
	mkdir -p build
	$(NVCC) $(NVCCFLAGS) $(SOURCE) -o $(TARGET)

clean:
	rm -rf build
