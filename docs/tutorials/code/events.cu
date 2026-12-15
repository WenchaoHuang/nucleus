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
#include <nucleus/event.h>
#include <nucleus/launch_utils.cuh>
#include <nucleus/runtime.h>
#include <nucleus/stream.h>

#include <iostream>
#include <memory>


__global__ void square(dev::Span<int> values)
{
	CUDA_for(i, values.size());

	values[i] *= values[i];
}


int main()
{
	auto device = ns::Runtime::device(0);
	ns::Stream producer(device);
	ns::Stream consumer(device);
	ns::Event ready(device);
	ns::TimedEvent start(device), stop(device);

	constexpr int count = 65536;
	ns::Array<int> values(device->default_allocator(), count);
	ns::Array<int> host(std::make_shared<ns::HostAllocator>(), count);

	producer.fill(values.span(), 7).record(ready);

	consumer.wait_for(ready).record(start);
	consumer.launch(square, ns::ceil_div(count, 256), 256)(values.span());
	consumer.record(stop).memcpy(host.data(), values.data(), count);
	consumer.sync();

	for (int i = 0; i < count; i++)
		if (host[i] != 49)
			return 1;

	std::cout << "Squared " << count << " sevens in " << (stop - start).count() << " ns\n";
	return 0;
}
