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

#include <span>
#include <vector>
#include <functional>
#include <nucleus/array.h>
#include <nucleus/stream.h>
#include <nucleus/device.h>
#include <nucleus/runtime.h>
#include <nucleus/array_2d.h>
#include <nucleus/array_3d.h>
#include <nucleus/image_1d.h>
#include <nucleus/image_2d.h>
#include <nucleus/image_3d.h>
#include <nucleus/launch_utils.cuh>
#include <device_launch_parameters.h>

/*********************************************************************************
*******************************    stream_event    *******************************
*********************************************************************************/

// Only the destination determines the texel type when copying from an image.
template<typename Dst, typename Src> concept can_memcpy = requires(ns::Stream & stream, Dst dst, Src src)
{
	stream.memcpy(dst, src, 1);
};


static_assert(can_memcpy<int *, ns::ImagePtr<int>>);
static_assert(!can_memcpy<int *, ns::ImagePtr<void>>);
static_assert(can_memcpy<int *, ns::ImagePtr<const int>>);
static_assert(can_memcpy<ns::ImagePtr<int>, const int *>);
static_assert(!can_memcpy<ns::ImagePtr<const int>, const int *>);
static_assert(!can_memcpy<ns::ImagePtr<int>, ns::ImagePtr<float>>);
static_assert(can_memcpy<ns::ImagePtr<int>, ns::ImagePtr<const int>>);
static_assert(can_memcpy<ns::ImagePtr<void>, ns::ImagePtr<const void>>);

// A legacy element count must not silently become a byte count.
template<typename Type> concept can_memcpy_2d = requires(ns::Stream & stream, Type * dst, const Type * src)
{
	stream.memcpy_2d(dst, 16, src, 16, 16, 2);
};

template<typename Type> concept can_memcpy_3d = requires(ns::Stream & stream, Type * dst, const Type * src)
{
	stream.memcpy_3d(dst, 16, 2, src, 16, 2, 16, 2, 3);
};

template<typename Dst, typename Src> concept can_copy_views = requires(ns::Stream & stream, Dst dst, Src src)
{
	stream.copy(dst, src);
};

static_assert(can_memcpy<void *, const void *> && !can_memcpy<int *, const int *>);
static_assert(can_memcpy_2d<void> && !can_memcpy_2d<float>);
static_assert(can_memcpy_3d<void> && !can_memcpy_3d<int>);
static_assert(can_copy_views<dev::Span<float>, dev::Span<const int, 3>>);
static_assert(!can_copy_views<dev::Span<const int>, dev::Span<int>>);
static_assert(!can_copy_views<dev::Span<float>, ns::Span<const int>>);
static_assert(!can_copy_views<ns::Span<float>, dev::Span<int>>);
static_assert(!can_copy_views<dev::Span2D<const int>, dev::Span2D<int>>);
static_assert(!can_copy_views<dev::Span2D<int>, dev::Span3D<int>>);


__constant__ int cache[100];
__device__ int symbol_value;

__global__ void test_kernel()
{
	CUDA_for(i, 1);

	printf("device: Happy Nucleus!\n");
}


//!	@brief		Copies a symbol with offsets in elements and bytes.
static void test_stream_symbol_copy()
{
	auto device = ns::Runtime::device(0);
	auto & stream = device->default_stream();
	const int input[] = { 17, 23 };
	int output[2] = {};

	stream.memcpy_to_symbol(cache, 2, input, 1);
	stream.memcpy_to_symbol<void>(cache, 3 * sizeof(int), input + 1, sizeof(int));
	stream.memcpy_from_symbol<void>(output, cache, 2 * sizeof(int), sizeof(int));
	stream.memcpy_from_symbol(output + 1, cache, 3, 1).sync();
	assert(output[0] == 17 && output[1] == 23);

	// Copy through the symbol between two distinct ranges of device memory.
	ns::Array<int> data(device->default_allocator(), 4);
	const int values[] = { 31, 47, -1, -1 };

	stream.copy(data.data(), values, 4);
	stream.memcpy_to_symbol(cache, 2, data.data(), 2);
	stream.memcpy_from_symbol(data.data() + 2, cache, 2, 2);
	stream.copy(output, data.data() + 2, 2).sync();
	assert(output[0] == 31 && output[1] == 47);
}


//!	@brief		Resolves symbols on the selected device independently of the stream used for the copy.
static void test_stream_symbol_address()
{
	auto device = ns::Runtime::device(0);
	auto & stream = device->default_stream();
	const int input[] = { 4, 9 };
	int output[2] = {};

	auto value = device->get_symbol_address(&symbol_value);
	stream.memcpy_to_symbol(&symbol_value, input, 1);
	stream.copy(output, value, 1).sync();
	assert(output[0] == input[0]);

	auto local = device->get_symbol_address(cache);
	stream.copy(local + 2, input, 2);
	stream.memcpy_from_symbol(output, cache, 2, 2).sync();
	assert(output[0] == 4 && output[1] == 9);

	if (ns::Runtime::devices().size() > 1)
	{
		auto other = ns::Runtime::device(1);
		auto remote = other->get_symbol_address(cache);
		stream.copy(remote + 2, input + 1, 1).sync();

		other->default_stream().memcpy_from_symbol(output, cache, 2, 1).sync();
		stream.memcpy_from_symbol(output + 1, cache, 2, 1).sync();
		assert(output[0] == 9 && output[1] == 4);
	}
}


//!	@brief		Checks host transfers with fixed and dynamic spans, subranges and larger destinations.
static void test_stream_host_span()
{
	auto device = ns::Runtime::device(0);
	auto & stream = device->default_stream();
	ns::Array<int> data(device->default_allocator(), 6);

	const int input[] = { 1, 2, 3, 4 };
	int output[8] = {};
	const ns::Span<const int, 4> src(input);
	ns::Span<int, 8> dst(output);

	stream.fill(data.span(), -1).copy(data.span<6>(), src);
	stream.copy(dst, data.cspan<6>()).sync();
	assert(output[0] == 1 && output[1] == 2 && output[2] == 3 && output[3] == 4);
	assert(output[4] == -1 && output[5] == -1 && output[6] == 0 && output[7] == 0);

	// Copy only the selected ranges and leave the surrounding host elements untouched.
	int replacement[] = { 0, 5, 6, 0 };
	stream.copy(data.subspan(1, 2), std::span(replacement).subspan<1, 2>());
	stream.copy(dst.subspan(2, 3), data.subspan(1, 2)).sync();
	assert(output[1] == 2 && output[2] == 5 && output[3] == 6 && output[4] == -1);

	const std::vector<int> values = { 7, 8, 9 };
	std::vector<int> result(values.size());
	stream.copy(data.span(), values).copy(result, data.csubspan(0, values.size())).sync();
	assert(result == values);
}


//!	@brief		Checks typed fills, byte fills and copies between device spans.
static void test_stream_span()
{
	auto device = ns::Runtime::device(0);
	auto allocator = device->default_allocator();
	auto & stream = device->default_stream();

	ns::Array<int>		src(allocator, 8);
	ns::Array<int>		dst(allocator, 12);
	ns::Array<float>	float_src(allocator, 4);
	ns::Array<float>	float_dst(allocator, 4);
	ns::Array2D<int>	src_2d(allocator, 5, 3);
	ns::Array2D<int>	dst_2d(allocator, 7, 4);
	ns::Array3D<int>	src_3d(allocator, 5, 3, 2);
	ns::Array3D<int>	dst_3d(allocator, 7, 4, 3);

	std::vector<int> host_data(dst.size());

	// Copy fixed and dynamic subspans without touching the surrounding elements.
	stream.fill(src.span<8>(), 7, 32).memset(src.subspan<2>(2), 1);
	stream.fill(dst.span(), -1).copy(dst.subspan(1, 6), src.csubspan<4>(1));
	stream.copy(dst.subspan<3>(7), src.subspan(3, 3));
	stream.copy(host_data.data(), dst.data(), dst.size()).sync();

	const std::vector<int> expected = { -1, 7, 0x01010101, 0x01010101, 7, -1, -1, 0x01010101, 7, 7, -1, -1 };
	assert(host_data == expected);

	// Deduce the element type from the span when filling with an integer literal.
	float float_data[4]{};

	stream.fill(float_src.span(), 1.0f).fill(float_src.subspan(1, 2), 0.0f);
	stream.copy(float_dst.span(), float_src.cspan());
	stream.copy(float_data, float_dst.data(), float_dst.size()).sync();

	assert(float_data[0] == 1.0f && float_data[1] == 0.0f);
	assert(float_data[2] == 0.0f && float_data[3] == 1.0f);

	// The destination has a longer row and an extra row.
	host_data.resize(dst_2d.size());
	stream.fill(src_2d.span<5>(), 2).fill(src_2d.span<5, 3>()[1], 3);
	stream.memset(dst_2d.span<7, 4>(), 1).copy(dst_2d.span<ns::dyn, 4>(), src_2d.cspan<5, 3>());
	stream.copy(host_data.data(), dst_2d.data(), dst_2d.size()).sync();

	for (size_t y = 0; y < dst_2d.height(); y++)
	{
		for (size_t x = 0; x < dst_2d.width(); x++)
		{
			const bool copied = x < src_2d.width() && y < src_2d.height();
			const int value = y == 1 ? 3 : 2;

			assert(host_data[y * dst_2d.width() + x] == (copied ? value : 0x01010101));
		}
	}

	// Each plane starts at its own span's pitch times its height.
	host_data.resize(dst_3d.size());
	stream.fill(src_3d.span<5, 3, 2>(), 4).fill(src_3d.span()[1], 5);
	stream.memset(dst_3d.span<ns::dyn, 4>(), 1).copy(dst_3d.span<7, 4, 3>(), src_3d.span<5>());
	stream.copy(host_data.data(), dst_3d.data(), dst_3d.size()).sync();

	for (size_t z = 0; z < dst_3d.depth(); z++)
	{
		for (size_t y = 0; y < dst_3d.height(); y++)
		{
			for (size_t x = 0; x < dst_3d.width(); x++)
			{
				const bool copied = x < src_3d.width() && y < src_3d.height() && z < src_3d.depth();
				const int value = z == 1 ? 5 : 4;

				assert(host_data[(z * dst_3d.height() + y) * dst_3d.width() + x] == (copied ? value : 0x01010101));
			}
		}
	}
}


//!	@brief		Converts values in both directions, including a partial final block.
static void test_stream_conversion()
{
	auto device = ns::Runtime::device(0);
	auto allocator = device->default_allocator();
	ns::Stream stream(device);

	ns::Array<float> input(allocator, 513);
	ns::Array<int> integers(allocator, 515);
	ns::Array<double> output(allocator, 515);
	std::vector<float> values(input.size());
	std::vector<double> result(output.size());

	for (size_t i = 0; i < values.size(); ++i)
		values[i] = static_cast<float>(i) - 255.75f;

	stream.copy(input.span(), values).fill(integers.span(), -500);
	stream.copy(integers.subspan(1), input.cspan<513>());
	stream.copy(output.data(), integers.data(), integers.size());
	stream.copy(result, output.cspan()).sync();

	assert(result.front() == -500 && result.back() == -500);
	for (size_t i = 0; i < values.size(); ++i)
		assert(result[i + 1] == static_cast<int>(values[i]));
}


//!	@brief		Converts a rectangle into every other column and leaves the gaps untouched.
static void test_stream_strides()
{
	auto device = ns::Runtime::device(0);
	auto allocator = device->default_allocator();
	auto & stream = device->default_stream();
	ns::Array2D<int> input(allocator, 4, 2);
	ns::Array<float> storage(allocator, 14);
	const int values[] = { 1, 2, 3, 4, 5, 6, 7, 8 };
	float result[14]{};

	using View = dev::MDSpan<float, dev::Extents<size_t, 2, 3>, dev::LayoutStride>;
	View dst(storage.data() + 1, View::mapping_type({}, { 7, 2 }));

	stream.copy(input.data(), values, 8).fill(storage.span(), -1.0f);
	stream.copy(dst, input.csubspan<3, 2>(1, 0));
	stream.fill(dst.subspan<1, 2>(1, 0), 0.5f);
	stream.copy(result, storage.cspan()).sync();

	const float expected[] = { -1, 2, -1, 0.5f, -1, 4, -1, -1, 6, -1, 0.5f, -1, 8, -1 };
	for (size_t i = 0; i < 14; ++i)
		assert(result[i] == expected[i]);
}


//!	@brief		Preserves the row and slice pitches of nested boxes when copying and filling.
static void test_stream_subspan()
{
	auto device = ns::Runtime::device(0);
	auto allocator = device->default_allocator();
	auto & stream = device->default_stream();
	ns::Array3D<int> input(allocator, 6, 4, 3);
	ns::Array3D<int> temp(allocator, 7, 5, 4);
	ns::Array3D<float> output(allocator, 8, 6, 4);
	std::vector<int> values(input.size());
	std::vector<float> result(output.size());

	for (size_t i = 0; i < values.size(); ++i)
		values[i] = static_cast<int>(i);

	stream.copy(input.data(), values.data(), values.size());
	stream.fill(temp.span(), -1).fill(output.span(), -2.0f);
	auto box = temp.subspan(1, 1, 0).subspan<3, ns::dyn, 2>(1, 1, 1, 2);
	stream.copy(box, input.csubspan<3, 2, 2>(1, 1, 0));
	stream.fill(box.subspan(1, 0, 0, 1, 2, 2), 99, 32);
	stream.copy(output.subspan(1, 1, 1), box);
	stream.fill(output.subspan(8, 0, 0), 0.0f);
	stream.copy(output.span(), output.csubspan(0, 6, 0));
	stream.copy(result.data(), output.data(), output.size()).sync();

	for (size_t z = 0; z < output.depth(); ++z)
		for (size_t y = 0; y < output.height(); ++y)
			for (size_t x = 0; x < output.width(); ++x)
			{
				const bool inside = x >= 1 && x <= 3 && y >= 1 && y <= 2 && z >= 1 && z <= 2;
				const size_t index = (z * output.height() + y) * output.width() + x;
				const int expected = inside ? (x == 2 ? 99 : values[((z - 1) * input.height() + y) * input.width() + x]) : -2;
				assert(result[index] == expected);
			}
}


//!	@brief		Copies a rectangle between different image positions and checks the surrounding texels.
static void test_stream_image()
{
	auto device = ns::Runtime::device(0);
	auto allocator = device->default_allocator();
	auto & stream = device->default_stream();

	ns::Image3D<int> src(allocator, 4, 3, 2);
	ns::Image3D<int> dst(allocator, 4, 3, 2);
	constexpr size_t pitch = 4 * sizeof(int);
	const int input[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
	const int zeros[24] = {};
	int output[24] = {};

	stream.memcpy_3d(src.data().offset(0, 0, 1), input, pitch, 2, 4, 2, 1);
	stream.memcpy_3d(dst.data(), zeros, pitch, 3, 4, 3, 2);
	stream.memcpy_3d(dst.data() + ns::ulonglong3{ 2, 1, 0 }, src.cdata().offset(1, 0, 1), 2, 2, 1);
	stream.memcpy_3d(output, pitch, 3, dst.cdata(), 4, 3, 2).sync();

	const int expected[24] = { 0, 0, 0, 0, 0, 0, 2, 3, 0, 0, 6, 7 };
	for (size_t i = 0; i < dst.width() * dst.height() * dst.depth(); i++)
	{
		assert(output[i] == expected[i]);
	}
}


void test_stream()
{
	test_stream_span();
	test_stream_image();
	test_stream_symbol_copy();
	test_stream_symbol_address();
	test_stream_host_span();
	test_stream_conversion();
	test_stream_strides();
	test_stream_subspan();

	auto device = ns::Runtime::device(0);
	auto allocator = device->default_allocator();
	auto & stream = device->default_stream();

	stream.sync();
	stream.is_idle();
	stream.set_force_sync(true);
	stream.set_force_sync(false);
	assert(stream.device() == device);
	assert(stream.handle() == nullptr);

	int a;
	auto pfnTask = [](int*) { printf("host: Happy Nucleus!\n"); };
	stream.launch_host_func<int>(pfnTask, &a);
	stream.launch(test_kernel, ns::ceil_div(15, 32), 32)();

	std::vector<int>	host_data(100, 33);
	ns::Array<int>		dev_data1(allocator, 100);
	ns::Array2D<int>	dev_data2(allocator, 10, 10);
	ns::Array3D<int>	dev_data3(allocator, 2, 5, 10);
	ns::Image1D<int>	dev_data4(allocator, 100);
	ns::Image2D<int>	dev_data5(allocator, 10, 10);
	ns::Image3D<int>	dev_data6(allocator, 2, 5, 10);

	stream.fill(dev_data1.data(), 1, dev_data1.size());
	stream.memcpy(static_cast<void*>(host_data.data()), dev_data1.data(), dev_data1.size_bytes()).sync();

	for (size_t i = 0; i < host_data.size(); i++)
	{
		assert(host_data[i] == 1);
	}

	stream.fill(dev_data2.data(), 2, dev_data2.size());
	stream.memcpy_2d(static_cast<void*>(host_data.data()), dev_data2.pitch(), dev_data2.data(), dev_data2.pitch(), dev_data2.width() * sizeof(int), dev_data2.height()).sync();
	
	for (size_t i = 0; i < host_data.size(); i++)
	{
		assert(host_data[i] == 2);
	}

	stream.fill(dev_data3.data(), 3, dev_data3.size());
	stream.memcpy_3d(static_cast<void*>(host_data.data()), dev_data3.pitch(), dev_data3.height(), dev_data3.data(), dev_data3.pitch(), dev_data3.height(), dev_data3.width() * sizeof(int), dev_data3.height(), dev_data3.depth()).sync();

	for (size_t i = 0; i < host_data.size(); i++)
	{
		assert(host_data[i] == 3);
	}

	stream.fill(dev_data1.data(), 4, dev_data1.size());
	stream.memcpy(dev_data4.data(), dev_data1.data(), dev_data1.size());
	stream.memcpy(host_data.data(), dev_data4.data(), dev_data1.size()).sync();

	for (size_t i = 0; i < host_data.size(); i++)
	{
		assert(host_data[i] == 4);
	}

	stream.fill(dev_data2.data(), 5, dev_data2.size());
	stream.memcpy_2d(dev_data5.data(), dev_data2.data(), dev_data2.pitch(), dev_data2.width(), dev_data2.height());
	stream.memcpy_2d(host_data.data(), dev_data2.pitch(), dev_data5.data(), dev_data2.width(), dev_data2.height()).sync();

	for (size_t i = 0; i < host_data.size(); i++)
	{
		assert(host_data[i] == 5);
	}

	stream.fill(dev_data3.data(), 6, dev_data3.size());
	stream.memcpy_3d(dev_data6.data(), dev_data3.data(), dev_data3.pitch(), dev_data3.height(), dev_data3.width(), dev_data3.height(), dev_data3.depth());
	stream.memcpy_3d(host_data.data(), dev_data3.pitch(), dev_data3.height(), dev_data6.data(), dev_data3.width(), dev_data3.height(), dev_data3.depth()).sync();

	for (size_t i = 0; i < host_data.size(); i++)
	{
		assert(host_data[i] == 6);
	}

	host_data.assign(100, 7);
	stream.memcpy_to_symbol(cache, host_data.data(), host_data.size()).sync();
	host_data.assign(100, 0);
	stream.memcpy_from_symbol(host_data.data(), cache, host_data.size()).sync();

	for (size_t i = 0; i < host_data.size(); i++)
	{
		assert(host_data[i] == 7);
	}
}
