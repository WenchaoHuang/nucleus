/**
 *	Copyright (c) 2025 Wenchao Huang <physhuangwenchao@gmail.com>
 *
 *	Permission is hereby granted, free of charge, to any person obtaining a copy
 *	of this software and associated documentation files (the "Software"), to deal
 *	in the Software without restriction, including without limitation the rights
 *	to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 *	copies of the Software, and to permit persons to whom the Software is
 *	furnished to do so, subject to the following conditions:
 *
 *	The above copyright notice and this permission notice shall be included in all
 *	copies or substantial portions of the Software.
 *
 *	THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 *	IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 *	FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 *	AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 *	LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 *	OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 *	SOFTWARE.
 */

#include <nucleus/array_2d.h>
#include <nucleus/device.h>
#include <nucleus/launch_utils.cuh>
#include <nucleus/runtime.h>
#include <nucleus/stream.h>

#include <fstream>
#include <iostream>
#include <vector>


struct Pixel
{
	unsigned char r, g, b;
};

static_assert(sizeof(Pixel) == 3);


__device__ float3 color_at(float x, float y)
{
	for (int i = 0; i < 240; i++)
	{
		const float next_x = x * x - y * y - 0.8f;
		y = 2.0f * x * y + 0.156f;
		x = next_x;
		const float r2 = x * x + y * y;
		if (r2 > 256.0f)
		{
			const float smooth = i + 2.0f - log2f(0.5f * logf(r2));
			const float t = fmaxf(0.0f, log2f(1.0f + smooth) * 2.4f - 5.5f);
			const float3 palette[]{
				{  6,  14,  33 }, {  8,  27,  51 }, {  9,  62,  91 },
				{ 15, 158, 172 }, { 98, 235, 210 }, { 252, 241, 179 },
				{ 247, 145,  68 }, { 174,  56,  65 }, {  40,  35,  77 }
			};
			const float3 a = palette[int(t) % 9];
			const float3 b = palette[(int(t) + 1) % 9];
			const float k = t - floorf(t);
			return { a.x + k * (b.x - a.x), a.y + k * (b.y - a.y), a.z + k * (b.z - a.z) };
		}
	}
	return { 6, 14, 33 };
}


__global__ void render(dev::Span2D<Pixel> pixels)
{
	const int x = blockIdx.x * blockDim.x + threadIdx.x;
	const int y = blockIdx.y * blockDim.y + threadIdx.y;
	if (x >= pixels.width() || y >= pixels.height())
		return;

	const float step = 3.4f / pixels.width();
	float3 sum{};
	for (int j = 0; j < 2; j++)
		for (int i = 0; i < 2; i++)
		{
			const float u = (x + 0.25f + 0.5f * i - 0.5f * pixels.width()) * step;
			const float v = (y + 0.25f + 0.5f * j - 0.5f * pixels.height()) * step;
			const auto rgb = color_at(u, v);
			sum.x += rgb.x;
			sum.y += rgb.y;
			sum.z += rgb.z;
		}

	pixels(y, x) = Pixel{ static_cast<unsigned char>(sum.x / 4),
	                      static_cast<unsigned char>(sum.y / 4),
	                      static_cast<unsigned char>(sum.z / 4) };
}


int main()
{
	auto device = ns::Runtime::device(0);
	auto & stream = device->default_stream();
	constexpr int width = 1800, height = 840;
	ns::Array2D<Pixel> frame(device->default_allocator(), width, height);
	std::vector<Pixel> host(frame.size());

	const dim3 block(16, 16);
	const dim3 grid(ns::ceil_div(width, block.x), ns::ceil_div(height, block.y));
	stream.launch(render, grid, block)(frame.span());
	stream.memcpy(host.data(), frame.data(), frame.size());
	stream.sync();

	std::ofstream file("julia.ppm", std::ios::binary);
	file << "P6\n" << width << ' ' << height << "\n255\n";
	file.write(reinterpret_cast<const char *>(host.data()), frame.size_bytes());
	file.close();
	if (!file)
		return 1;

	std::cout << "Wrote julia.ppm (" << width << " x " << height << ")\n";
	return 0;
}
