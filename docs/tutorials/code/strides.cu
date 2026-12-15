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
#include <nucleus/device_mdspan.h>
#include <nucleus/launch_utils.cuh>
#include <nucleus/runtime.h>
#include <nucleus/stream.h>

#include <array>
#include <iostream>


using Shape = dev::DExtents<size_t, 2>;
using Tile = dev::MDSpan<int, Shape, dev::LayoutStride>;


__global__ void number_cells(Tile tile)
{
	const auto x = blockIdx.x * blockDim.x + threadIdx.x;
	const auto y = blockIdx.y * blockDim.y + threadIdx.y;
	if (x < tile.extent(1) && y < tile.extent(0))
		tile(y, x) = 10 * y + x;
}


int main()
{
	auto device = ns::Runtime::device(0);
	auto & stream = device->default_stream();

	constexpr size_t width = 6, height = 4;
	ns::Array2D<int> grid(device->default_allocator(), width, height);
	stream.fill(grid.span(), -1);

	const size_t strides[]{ grid.stride(0), grid.stride(1) };
	Tile::mapping_type mapping(Shape(2, 3), strides);
	Tile tile(grid.data() + width + 1, mapping);

	stream.launch(number_cells, dim3(1), dim3(8, 8))(tile);
	std::array<int, width * height> host{};
	stream.memcpy(host.data(), grid.data(), grid.size());
	stream.sync();

	for (size_t i = 0; i < host.size(); i++)
		std::cout << host[i] << ((i + 1) % width == 0 ? '\n' : ' ');

	const std::array<int, width * height> expected{
		-1, -1, -1, -1, -1, -1,
		-1,  0,  1,  2, -1, -1,
		-1, 10, 11, 12, -1, -1,
		-1, -1, -1, -1, -1, -1
	};
	return host == expected ? 0 : 1;
}
