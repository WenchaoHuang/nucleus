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

#include <nucleus/allocator.h>
#include <nucleus/array.h>
#include <nucleus/device.h>
#include <nucleus/graph.h>
#include <nucleus/launch_utils.cuh>
#include <nucleus/runtime.h>
#include <nucleus/stream.h>

#include <iostream>
#include <memory>


__global__ void add(dev::Span<int> a, dev::Span<const int> b)
{
	CUDA_for(i, a.size());

	a[i] += b[i];
}


int main()
{
	auto device = ns::Runtime::device(0);
	auto & stream = device->default_stream();
	constexpr int count = 256;
	ns::Array<int> a(device->default_allocator(), count);
	ns::Array<int> b(device->default_allocator(), count);
	ns::Array<int> host(std::make_shared<ns::HostAllocator>(), count);
	ns::Graph graph;

	for (int value : { 2, 5 })
	{
		graph.restart();
		auto left = graph.memset(a.data(), value, count);
		auto right = graph.memset(b.data(), 10, count);
		auto sum = graph.launch(add, { left, right }, 1, count)(a.span(), b.cspan());
		graph.memcpy(host.data(), a.data(), count, { sum });

		for (int replay = 0; replay < 2; replay++)
		{
			graph.execute(&stream);
			stream.sync();

			for (int i = 0; i < count; i++)
				if (host[i] != value + 10)
					return 1;

			std::cout << host[0] << '\n';
		}
	}
	return 0;
}
