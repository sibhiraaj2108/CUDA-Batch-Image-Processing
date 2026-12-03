/**
 * @file image_processing.cu
 * @brief CUDA kernels and device memory management for 5-stage batch image processing.
 * @author Sibhiraaj R (sibhiraaj2108)
 */
#include "image_processing.h"
#include <cuda_runtime.h>
#include <chrono>
#include <cstdlib>
#include <stdexcept>
#include <limits>

namespace {

void Check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

struct DeviceBuffer {
    uint8_t* ptr = nullptr;

    explicit DeviceBuffer(size_t n) {
        Check(cudaMalloc(
            reinterpret_cast<void**>(&ptr), n
        ));
    }

    ~DeviceBuffer() {
        if (ptr) cudaFree(ptr);
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

struct Event {
    cudaEvent_t value{};

    Event() {
        Check(cudaEventCreate(&value));
    }

    ~Event() {
        cudaEventDestroy(value);
    }

    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
};

__constant__ int weights[3] = {1, 2, 1};

__device__ int Sample(
    const uint8_t* p,
    int base, int x, int y,
    int w, int h
) {
    x = max(0, min(w - 1, x));
    y = max(0, min(h - 1, y));
    return p[base + y * w + x];
}

__global__ void GrayscaleKernel(
    const uint8_t* rgb,
    uint8_t* gray,
    int size
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < size)
        gray[i] = (
            77 * rgb[3*i] +
            150 * rgb[3*i+1] +
            29 * rgb[3*i+2] + 128
        ) / 256;
}

__global__ void GaussianBlurKernel(
    const uint8_t* gray,
    uint8_t* blur,
    int size, int w, int h
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= size) return;

    int plane = w * h;
    int base = i / plane * plane;
    int x = i % w;
    int y = i % plane / w;
    int sum = 0;

    for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx)
            sum += weights[dy+1] * weights[dx+1]
                * Sample(gray, base, x+dx, y+dy, w, h);

    blur[i] = (sum + 8) / 16;
}

__global__ void SobelKernel(
    const uint8_t* blur,
    uint8_t* edge,
    int size, int w, int h
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= size) return;

    int plane = w * h;
    int base = i / plane * plane;
    int x = i % w;
    int y = i % plane / w;

    int gx = 0, gy = 0;

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {

            int v = Sample(
                blur, base, x+dx, y+dy, w, h
            );

            gx += dx * weights[dy+1] * v;
            gy += dy * weights[dx+1] * v;
        }
    }

    edge[i] = min(255, abs(gx) + abs(gy));
}

__global__ void ThresholdKernel(
    const uint8_t* gray,
    uint8_t* output,
    int size, int threshold
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < size)
        output[i] = gray[i] >= threshold ? 255 : 0;
}

// 3x3 sharpening filter: [ 0 -1  0; -1  5 -1; 0 -1  0 ].
__global__ void SharpenKernel(
    const uint8_t* blur,
    uint8_t* output,
    int size, int w, int h
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;

    int plane = w * h;
    int base = i / plane * plane;
    int x = i % w;
    int y = i % plane / w;

    int center = Sample(blur, base, x, y, w, h) * 5;
    int neighbors =
        Sample(blur, base, x - 1, y, w, h) +
        Sample(blur, base, x + 1, y, w, h) +
        Sample(blur, base, x, y - 1, w, h) +
        Sample(blur, base, x, y + 1, w, h);

    output[i] = static_cast<uint8_t>(
        max(0, min(255, center - neighbors))
    );
}

} // namespace

std::string GpuName() {
    int device = 0;
    cudaDeviceProp p{};

    Check(cudaGetDevice(&device));
    Check(cudaGetDeviceProperties(&p, device));

    return p.name;
}

Outputs ProcessGpu(
    const Bytes& rgb,
    int n, int w, int h,
    int threads, int threshold,
    Timing& timing
) {
    if (n <= 0 || w <= 0 || h <= 0 ||
        threads <= 0 || threads > 1024 ||
        threshold < 0 || threshold > 255)
        throw std::invalid_argument("Invalid GPU arguments");

    size_t count = static_cast<size_t>(n) * w * h;

    if (count > std::numeric_limits<int>::max()/3 ||
        rgb.size() != 3*count)
        throw std::invalid_argument("Invalid RGB buffer");

    int device = 0;
    cudaDeviceProp properties{};

    Check(cudaGetDevice(&device));
    Check(cudaGetDeviceProperties(&properties, device));

    if (threads > properties.maxThreadsPerBlock)
        throw std::invalid_argument("Invalid thread count");

    int size = static_cast<int>(count);
    int blocks = (size + threads - 1) / threads;

    auto start = std::chrono::steady_clock::now();

    Outputs out;

    {
        DeviceBuffer input(3*count);
        DeviceBuffer gray(count);
        DeviceBuffer blur(count);
        DeviceBuffer edge(count);
        DeviceBuffer binary(count);
        DeviceBuffer sharpen(count);

        Event begin, end;

        Check(cudaMemcpy(
            input.ptr, rgb.data(), 3*count,
            cudaMemcpyHostToDevice
        ));

        Check(cudaEventRecord(begin.value));

        GrayscaleKernel<<<blocks, threads>>>(
            input.ptr, gray.ptr, size
        );

        Check(cudaGetLastError());

        GaussianBlurKernel<<<blocks, threads>>>(
            gray.ptr, blur.ptr, size, w, h
        );

        Check(cudaGetLastError());

        SobelKernel<<<blocks, threads>>>(
            blur.ptr, edge.ptr, size, w, h
        );

        Check(cudaGetLastError());

        ThresholdKernel<<<blocks, threads>>>(
            gray.ptr, binary.ptr, size, threshold
        );

        Check(cudaGetLastError());

        SharpenKernel<<<blocks, threads>>>(
            blur.ptr, sharpen.ptr, size, w, h
        );

        Check(cudaGetLastError());
        Check(cudaEventRecord(end.value));
        Check(cudaEventSynchronize(end.value));

        float elapsed = 0.0f;

        Check(cudaEventElapsedTime(
            &elapsed, begin.value, end.value
        ));

        out.gray.resize(count);
        out.blur.resize(count);
        out.edge.resize(count);
        out.threshold.resize(count);
        out.sharpen.resize(count);

        Check(cudaMemcpy(
            out.gray.data(), gray.ptr, count,
            cudaMemcpyDeviceToHost
        ));

        Check(cudaMemcpy(
            out.blur.data(), blur.ptr, count,
            cudaMemcpyDeviceToHost
        ));

        Check(cudaMemcpy(
            out.edge.data(), edge.ptr, count,
            cudaMemcpyDeviceToHost
        ));

        Check(cudaMemcpy(
            out.threshold.data(), binary.ptr, count,
            cudaMemcpyDeviceToHost
        ));

        Check(cudaMemcpy(
            out.sharpen.data(), sharpen.ptr, count,
            cudaMemcpyDeviceToHost
        ));

        timing.kernel_ms = elapsed;
    }

    timing.total_ms =
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start
        ).count();

    return out;
}
