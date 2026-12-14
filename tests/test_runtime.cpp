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
#include <nucleus/runtime.h>
#include <thread>
#include <latch>

/*********************************************************************************
*******************************    test_runtime    *******************************
*********************************************************************************/

void test_runtime()
{
	using ns::Runtime;
	auto runtime = Runtime::instance();
	auto allocator = ns::Runtime::default_allocator();
	auto device = Runtime::device(0);

	if (Runtime::version().major < 12 || !Runtime::driver_version().major || device != Runtime::devices().front())
		throw "Invalid CUDA runtime information";

	auto other = std::make_shared<ns::DeviceAllocator>(device);
	Runtime::set_default_allocator(other);

	bool valid = true;
	ns::Array<int> values(4);
	std::latch start(2);

	std::thread reader([&]
	{
		start.arrive_and_wait();

		for (int i = 0; i < 4096; ++i)
		{
			auto current = Runtime::default_allocator();
			if (Runtime::instance() != runtime || (current != allocator && current != other))
				valid = false;
		}
	});

	start.arrive_and_wait();

	for (int i = 0; i < 4096; ++i)
		Runtime::set_default_allocator(i % 2 ? allocator : other);

	reader.join();

	// Only the local shared pointer and the array still own the replacement allocator.
	if (other.use_count() != 2)
		throw "Concurrent default allocator access corrupted the reference count";

	if (!valid || values.allocator() != other || Runtime::default_allocator() != allocator)
		throw "Default allocator change affected existing allocations";
}
