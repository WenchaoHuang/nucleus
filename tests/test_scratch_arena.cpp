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

#include <new>
#include <cstdint>
#include <type_traits>
#include <nucleus/scratch_arena.h>

/*********************************************************************************
****************************    test_scratch_arena    ****************************
*********************************************************************************/

class ScratchArenaAllocator : public ns::Allocator
{

public:

	size_t offset = 0;
	size_t allocations = 0;
	size_t deallocations = 0;

private:

	void * do_allocate_memory(size_t bytes) override
	{
		allocations++;

		return static_cast<ns::byte*>(::operator new(bytes + offset)) + offset;
	}

	void do_deallocate_memory(void * ptr) override
	{
		deallocations++;

		::operator delete(static_cast<ns::byte*>(ptr) - offset);
	}
};


static void test_scratch_alignment()
{
	constexpr size_t flags_end = ns::aligned_end_offset<ns::byte>(0, 3);
	constexpr size_t bytes_end = ns::aligned_end_offset<ns::byte>(flags_end, 17, 128);
	constexpr size_t values_end = ns::aligned_end_offset<float>(bytes_end, 5, 256);
	constexpr size_t matrix_end = ns::aligned_end_offset<int>(values_end, 6, 512);
	constexpr size_t volume_end = ns::aligned_end_offset<float>(matrix_end, 12, 128);
	static_assert(bytes_end == 145);
	static_assert(values_end == 256 + 5 * sizeof(float));
	static_assert(matrix_end == 512 + 6 * sizeof(int));
	static_assert(ns::aligned_end_offset<double>(3, 1, 1) == ns::aligned_end_offset<double>(3, 1));
	static_assert(ns::aligned_end_offset<float>(3, 0, 512) == 3);

	auto allocator = std::make_shared<ScratchArenaAllocator>();
	allocator->offset = 1;
	constexpr size_t capacity = volume_end + 511;
	ns::ScratchArena arena(allocator, capacity);

	//	An unaligned base needs padding even for the first allocation.
	auto bytes = arena.allocate_bytes(17, 128);
	assert(reinterpret_cast<std::uintptr_t>(bytes.data()) % 128 == 0);
	assert(arena.used() > 17 && arena.used() <= 17 + 127);

	//	Align the first region and count its leading padding against the reserved bytes.
	arena.reuse();
	auto flags = arena.allocate_bytes(3, 512);
	const auto padding = arena.used() - flags.size();
	assert(padding > 0 && padding <= 511);
	assert(arena.capacity() == capacity);
	const auto base = reinterpret_cast<std::uintptr_t>(flags.data());
	assert(base % 512 == 0);
	assert(arena.allocate_bytes(0, 512).data() == nullptr);
	assert(arena.allocate<double>(0, 512).empty());
	assert(arena.used() == padding + flags_end);

	bytes = arena.allocate_bytes(17, 128);
	assert(bytes.data() == flags.data() + 128 && bytes.size() == 17);
	assert(arena.used() == padding + bytes_end);
	auto values = arena.allocate<float>(5, 256);
	assert(reinterpret_cast<std::uintptr_t>(values.data()) == base + 256);
	assert(arena.used() == padding + values_end);
	auto matrix = arena.allocate_2d<int>(3, 2, 512);
	assert(reinterpret_cast<std::uintptr_t>(matrix.data()) == base + 512);
	assert(matrix.size() == 6 && arena.used() == padding + matrix_end);
	auto volume = arena.allocate_3d<float>(3, 2, 2, 128);
	assert(reinterpret_cast<std::uintptr_t>(volume.data()) % 128 == 0);
	assert(volume.size() == 12 && arena.used() == padding + volume_end);
	assert(arena.remaining() == 511 - padding);

	arena.reserve(capacity);
	assert(arena.used() == padding + volume_end && allocator->allocations == 1);
	arena.reuse();
	auto reused = arena.allocate_bytes(3, 512);
	assert(reused.data() == flags.data());
	auto natural = arena.allocate<double>(1, 1);
	assert(reinterpret_cast<std::uintptr_t>(natural.data()) % alignof(double) == 0);
	arena.clear();
	assert(arena.capacity() == 0 && allocator->deallocations == 1);
}


void test_scratch_arena()
{
	static_assert(!std::is_copy_assignable_v<ns::ScratchArena>);
	static_assert(!std::is_copy_constructible_v<ns::ScratchArena>);

	static_assert(ns::ceil_div(SIZE_MAX, SIZE_MAX) == 1);
	static_assert(ns::align_up(size_t(UINT32_MAX) + 2, 4) == size_t(UINT32_MAX) + 5);
	static_assert(ns::aligned_end_offset<double>(3, 0) == 3);

	test_scratch_alignment();

	auto allocator = std::make_shared<ScratchArenaAllocator>();
	ns::ScratchArena arena(allocator);

	assert(arena.empty());
	assert(arena.used() == 0);
	assert(arena.capacity() == 0);
	assert(arena.remaining() == 0);
	assert(arena.allocator() == allocator);

	size_t required_capacity = 0;
	required_capacity = ns::aligned_end_offset<int>(required_capacity, 1);
	required_capacity = ns::aligned_end_offset<double>(required_capacity, 12);
	required_capacity = ns::aligned_end_offset<ns::byte>(required_capacity, 24);

	arena.reserve(required_capacity);
	arena.reuse();

	assert(!arena.empty());
	assert(arena.used() == 0);
	assert(arena.capacity() == required_capacity);
	assert(arena.remaining() == required_capacity);

	auto marker = arena.allocate<int>(1);
	auto matrix = arena.allocate_2d<double>(3, 4);
	auto volume = arena.allocate_3d<ns::byte>(2, 3, 4);

	const auto cached_address = reinterpret_cast<std::uintptr_t>(marker.data());

	assert(marker.size() == 1);
	assert(matrix.width() == 3);
	assert(matrix.height() == 4);
	assert(matrix.size() == 12);
	assert(volume.width() == 2);
	assert(volume.height() == 3);
	assert(volume.depth() == 4);
	assert(volume.size() == 24);
	assert(reinterpret_cast<std::uintptr_t>(matrix.data()) % alignof(double) == 0);
	assert(reinterpret_cast<std::uintptr_t>(volume.data()) % alignof(ns::byte) == 0);
	assert(arena.used() == required_capacity);
	assert(arena.remaining() == 0);

	arena.reuse();

	assert(arena.used() == 0);
	assert(arena.remaining() == required_capacity);
	assert(allocator->allocations == 1);
	assert(allocator->deallocations == 0);

	constexpr size_t smaller_capacity = ns::aligned_end_offset<int>(0, 4);

	arena.reserve(smaller_capacity);
	arena.reuse();

	auto values = arena.allocate<int>(4);

	assert(reinterpret_cast<std::uintptr_t>(values.data()) == cached_address);
	assert(arena.capacity() == required_capacity);
	assert(arena.used() == smaller_capacity);
	assert(allocator->deallocations == 0);
	assert(allocator->allocations == 1);

	arena.reserve(required_capacity * 2);

	assert(arena.used() == 0);
	assert(arena.capacity() == required_capacity * 2);
	assert(allocator->deallocations == 1);
	assert(allocator->allocations == 2);

	arena.reserve(required_capacity);

	assert(allocator->allocations == 2);
	assert(allocator->deallocations == 1);

	arena.clear();

	assert(arena.empty());
	assert(arena.used() == 0);
	assert(arena.capacity() == 0);
	assert(arena.remaining() == 0);
	assert(allocator->deallocations == 2);
	assert(allocator->allocations == 2);
}
