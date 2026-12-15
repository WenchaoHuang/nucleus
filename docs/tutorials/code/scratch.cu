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
#include <nucleus/launch_utils.cuh>
#include <nucleus/memory_pool.h>
#include <nucleus/runtime.h>
#include <nucleus/scratch_arena.h>
#include <nucleus/stream.h>

#include <array>
#include <iostream>
#include <memory>


int main()
{
	auto device = ns::Runtime::device(0);
	auto stream = std::make_shared<ns::Stream>(device);
	auto allocator = device->default_allocator();
	if (ns::MemoryPool::is_supported(device))
	{
		ns::MemoryPool pool(device);
		allocator = pool.create_allocator(stream);
	}

	constexpr size_t count = 8;
	constexpr size_t bytes = count * sizeof(int) + count * sizeof(float);
	std::array<int, count> ids{};
	std::array<float, count> weights{};
	ns::ScratchArena arena(allocator, bytes);

	for (int pass = 1; pass <= 3; pass++)
	{
		arena.reuse();
		auto keys = arena.allocate<int>(count);
		auto scores = arena.allocate2D<float>(4, 2);
		stream->fill(keys, pass).fill(scores, 0.5f * pass);
		stream->memcpy(ids, keys);
		stream->memcpy(weights.data(), scores.data(), count);
		stream->sync();

		for (size_t i = 0; i < count; i++)
			if (ids[i] != pass || weights[i] != 0.5f * pass)
				return 1;

		std::cout << "Pass " << pass << " used " << arena.used()
		          << " of " << arena.capacity() << " bytes\n";
	}

	arena.clear();
	stream->sync();
	return 0;
}
