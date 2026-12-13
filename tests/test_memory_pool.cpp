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

#include <nucleus/event.h>
#include <nucleus/array.h>
#include <nucleus/device.h>
#include <nucleus/stream.h>
#include <nucleus/memory_pool.h>
#include <nucleus/scratch_arena.h>

/*********************************************************************************
*****************************    test_memory_pool    *****************************
*********************************************************************************/

void test_memory_pool()
{
	auto device = ns::Runtime::device(0);

	if (!ns::MemoryPool::is_supported(device))
		return;

	auto stream = std::make_shared<ns::Stream>(device);

	std::weak_ptr<ns::Stream> owner = stream;

	ns::Array<int> retained;
	{
		ns::MemoryPool pool(device);

		pool.set_release_threshold(16 * 1024 * 1024);
		if (pool.release_threshold() != 16 * 1024 * 1024 || !pool.handle() || pool.device() != device)
			throw "Incorrect memory pool setup";

		auto alloc = pool.create_allocator(stream);
		if (alloc->allocation_stream() != stream.get() || device->default_allocator()->allocation_stream())
			throw "Incorrect allocation stream";

		ns::Stream consumer(device);
		ns::Event ready(device), done(device);

		int result = 0;
		{
			ns::ScratchArena arena(alloc, 65536);
			auto values = arena.allocate<int>(1024);

			stream->memset(values.data(), 0x12, values.size_bytes()).record(ready);
			consumer.wait_for(ready).memcpy(&result, values.data() + 1023, 1).record(done);
			stream->wait_for(done).sync();

			if (result != 0x12121212 || pool.used_bytes() < arena.capacity() || pool.reserved_bytes() < pool.used_bytes())
				throw "Incorrect stream-ordered scratch allocation";
		}

		stream->sync();

		if (pool.used_bytes())
			throw "Stream-ordered free left memory in use";

		auto reserved = pool.reserved_bytes();

		pool.trim_to();

		if (pool.reserved_bytes() > reserved)
			throw "Trimming increased the memory pool reservation";

		retained.reallocate(alloc, 256);

		stream->memset(retained.data(), 0x23, retained.size_bytes());
	}

	stream.reset();

	if (owner.expired())
		throw "A live pool allocation lost its stream";

	int result = 0;

	owner.lock()->memcpy(&result, retained.data(), 1).sync();

	retained.release();

	if (result != 0x23232323 || !owner.expired())
		throw "Incorrect memory pool or stream lifetime";
}
