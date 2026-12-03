/**
 * @file cpu_processing.cpp
 * @brief Sequential CPU reference implementation for pixel-by-pixel GPU verification.
 * @author Sibhiraaj R (sibhiraaj2108)
 */
#include "cpu_processing.h"
#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <limits>

Outputs ProcessCpu(
    const Bytes& rgb,
    int n, int w, int h,
    int threshold
) {
    if (n <= 0 || w <= 0 || h <= 0 ||
        threshold < 0 || threshold > 255)
        throw std::invalid_argument("Invalid CPU arguments");

    size_t count = static_cast<size_t>(n)*w*h;

    if (count > std::numeric_limits<int>::max()/3 ||
        rgb.size() != count*3)
        throw std::invalid_argument("Invalid RGB buffer");

    int plane = w*h;
    int size = static_cast<int>(count);

    Outputs out;

    out.gray.resize(size);
    out.blur.resize(size);
    out.edge.resize(size);
    out.threshold.resize(size);
    out.sharpen.resize(size);

    const int weights[3] = {1, 2, 1};

    for (int i = 0; i < size; ++i) {
        out.gray[i] = (
            77*rgb[3*i] +
            150*rgb[3*i+1] +
            29*rgb[3*i+2] + 128
        ) / 256;
    }

    for (int i = 0; i < size; ++i) {

        int base = i/plane*plane;
        int x = i%w;
        int y = i%plane/w;
        int sum = 0;

        for (int dy=-1; dy<=1; ++dy)
            for (int dx=-1; dx<=1; ++dx) {

                int nx = std::clamp(x+dx, 0, w-1);
                int ny = std::clamp(y+dy, 0, h-1);

                sum += weights[dy+1]*weights[dx+1]
                    *out.gray[base+ny*w+nx];
            }

        out.blur[i] = (sum+8)/16;
    }

    for (int i = 0; i < size; ++i) {

        int base = i/plane*plane;
        int x = i%w;
        int y = i%plane/w;
        int gx = 0, gy = 0;

        for (int dy=-1; dy<=1; ++dy)
            for (int dx=-1; dx<=1; ++dx) {

                int nx = std::clamp(x+dx, 0, w-1);
                int ny = std::clamp(y+dy, 0, h-1);

                int v = out.blur[base+ny*w+nx];

                gx += dx*weights[dy+1]*v;
                gy += dy*weights[dx+1]*v;
            }

        out.edge[i] = std::min(
            255, std::abs(gx)+std::abs(gy)
        );

        out.threshold[i] =
            out.gray[i] >= threshold ? 255 : 0;

        auto sample = [&](int sx, int sy) {
            sx = std::clamp(sx, 0, w-1);
            sy = std::clamp(sy, 0, h-1);
            return static_cast<int>(out.blur[base + sy*w + sx]);
        };

        int sharpened = 5*sample(x,y)
            - sample(x-1,y) - sample(x+1,y)
            - sample(x,y-1) - sample(x,y+1);
        out.sharpen[i] = static_cast<uint8_t>(
            std::clamp(sharpened, 0, 255)
        );
    }

    return out;
}
