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

#include <nucleus/device.h>
#include <nucleus/device_surface.h>
#include <nucleus/device_texture.h>
#include <nucleus/image_2d.h>
#include <nucleus/launch_utils.cuh>
#include <nucleus/runtime.h>
#include <nucleus/stream.h>
#include <nucleus/surface.h>
#include <nucleus/texture.h>

#include <array>
#include <iostream>


__global__ void brighten(dev::Tex2D<float> src, dev::Surf2D<float> dst)
{
	const int x = blockIdx.x * blockDim.x + threadIdx.x;
	const int y = blockIdx.y * blockDim.y + threadIdx.y;
	if (x >= dst.width() || y >= dst.height())
		return;

	const float u = (x + 0.5f) / dst.width();
	const float v = (y + 0.5f) / dst.height();
	dst.write(2.0f * src.fetch(u, v), x, y);
}


int main()
{
	auto device = ns::Runtime::device(0);
	auto & stream = device->default_stream();
	auto allocator = device->default_allocator();

	constexpr size_t width = 4, height = 3;
	const float input[]{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 };
	ns::Image2D<float> src(allocator, width, height);
	ns::Image2D<float> dst(allocator, width, height);
	stream.memcpy_2d(src.data(), input, width * sizeof(float), width, height);

	ns::Sampler sampler;
	sampler.filter_mode = ns::FilterMode::Nearest;
	sampler.normalized_coords = true;
	sampler.s_rgb = false;
	ns::Texture2D<float> texture(src, sampler);
	ns::Surface2D<float> surface(dst);
	stream.launch(brighten, dim3(1), dim3(8, 8))(texture.accessor(), surface.accessor());

	std::array<float, 4> region{};
	stream.memcpy_2d(region.data(), 2 * sizeof(float), dst.cdata().offset(1, 1), 2, 2);
	stream.sync();

	for (float value : region)
		std::cout << value << ' ';
	std::cout << '\n';

	const std::array<float, 4> expected{ 10, 12, 18, 20 };
	return region == expected ? 0 : 1;
}
