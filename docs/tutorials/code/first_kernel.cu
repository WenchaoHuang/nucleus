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

#include <nucleus/array.h>
#include <nucleus/device.h>
#include <nucleus/launch_utils.cuh>
#include <nucleus/runtime.h>
#include <nucleus/stream.h>

#include <iostream>
#include <numeric>
#include <vector>


__global__ void affine(dev::Span<int> values, int scale, int bias)
{
	CUDA_for(i, values.size());

	values[i] = scale * values[i] + bias;
}


int main()
{
	auto device = ns::Runtime::device(0);
	auto & stream = device->default_stream();

	constexpr int count = 1003;
	std::vector<int> host(count);
	std::iota(host.begin(), host.end(), 0);
	ns::Array<int> values(device->default_allocator(), count);

	constexpr int block_size = 256;
	const auto blocks = ns::ceil_div(count, block_size);

	stream.memcpy(values.span(), host);
	stream.launch(affine, blocks, block_size)(values.span(), 2, 1);
	stream.memcpy(host, values.cspan());
	stream.sync();

	for (int i = 0; i < count; i++)
	{
		if (host[i] != 2 * i + 1)
		{
			std::cerr << "Mismatch at " << i << " (got " << host[i] << ")\n";
			return 1;
		}
	}

	std::cout << "Checked " << count << " values, first = " << host.front()
	          << ", last = " << host.back() << '\n';
	return 0;
}
