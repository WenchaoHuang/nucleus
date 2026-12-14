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

#include <stdexcept>
#include <cuda_runtime.h>
#include <nucleus/device.h>
#include <nucleus/stream.h>
#include <nucleus/runtime.h>
#include <nucleus/array_2d.h>
#include <nucleus/array_3d.h>
#include <nucleus/device_mdspan.h>
#include <nucleus/launch_utils.cuh>

/*********************************************************************************
*****************************    test_dev_span_nd    *****************************
*********************************************************************************/

NS_CUDA_CALLABLE void test_dev_span_nd_func()
{
	using Plane = dev::MDSpan<int, dev::DExtents<size_t, 2>>;
	using Volume = dev::MDSpan<int, dev::DExtents<size_t, 3>>;

	static_assert(std::is_trivially_copyable_v<dev::Span<int>>);
	static_assert(std::is_trivially_copyable_v<dev::Span2D<int>>);
	static_assert(std::is_trivially_copyable_v<dev::Span3D<int>>);
	static_assert(sizeof(dev::Span2D<int>) == sizeof(dev::MDSpan<int, dev::DExtents<uint32_t, 2>>));
	static_assert(sizeof(dev::Span3D<int>) == sizeof(dev::MDSpan<int, dev::DExtents<uint32_t, 3>>));
	static_assert(std::is_convertible_v<dev::Span2D<int>, dev::Span2D<const int>>);
	static_assert(std::is_convertible_v<dev::Span3D<int>, dev::Span3D<const int>>);
	static_assert(std::is_constructible_v<dev::Span2D<int>, Plane>);
	static_assert(std::is_constructible_v<dev::Span3D<int>, Volume>);
	static_assert(!std::is_constructible_v<dev::Span2D<int>, dev::Span2D<const int>>);
	static_assert(!std::is_constructible_v<dev::Span3D<int>, dev::Span3D<const int>>);

	/*****************************************************************************
	**********************    Constructors and Observers    **********************
	*****************************************************************************/

	constexpr dev::Span<int> empty;
	constexpr dev::Span2D<int> empty_plane = nullptr;
	constexpr dev::Span3D<int> empty_volume;

	static_assert(empty.empty() && empty.width() == 0 && empty.pitch() == 0);
	static_assert(empty_plane.empty() && empty_plane.width() == 0 && empty_plane.height() == 0);
	static_assert(empty_volume.empty() && empty_volume.depth() == 0 && empty_volume.size() == 0);

	// Multiply the extents in size_t even though each dimension fits in uint32_t.
	constexpr dev::Span2D<int> large_plane(nullptr, 65536, 65536);
	constexpr dev::Span3D<int> large_volume(nullptr, 65536, 65536, 2);
	constexpr dev::Span2D<uint32_t> wide_row(nullptr, 1u << 30, 1);

	static_assert(wide_row.pitch() == (size_t{ 1 } << 32));
	static_assert(large_plane.size() == size_t{ 65536 } * 65536);
	static_assert(large_volume.stride(0) == large_plane.size());
	static_assert(large_volume.size() == 2 * large_plane.size());
	static_assert(large_volume.mapping()(1, 2, 3) == large_plane.size() + 2 * 65536 + 3);

	constexpr Volume large_view = large_volume;
	static_assert(large_view.size() == large_volume.size());
	static_assert(large_view.stride(0) == large_plane.size());

	// A null pointer can carry a non-empty shape.
	dev::Span<int> row(nullptr, 1024);
	dev::Span2D<int> plane(nullptr, 5, 3);
	dev::Span3D<int> volume(nullptr, 5, 3, 2);

	NS_ASSERT(row.empty() && row.size() == 1024 && row.bytes() == row.pitch());
	NS_ASSERT(plane.empty() && plane.size() == 15 && plane.pitch() == 5 * sizeof(int));
	NS_ASSERT(volume.empty() && volume.size() == 30 && volume.bytes() == 30 * sizeof(int));

	/*****************************************************************************
	****************************    Element Access    ****************************
	*****************************************************************************/

	int data[30]{};

	volume = dev::Span3D<int>(data, 5, 3, 2);
	plane = volume[1];
	row = plane[2];

	static_assert(std::is_same_v<decltype(volume[0]), dev::Span2D<int>>);
	static_assert(std::is_same_v<decltype(volume[0][0]), dev::Span<int>>);
	static_assert(std::is_same_v<decltype(volume[0][0][0]), int &>);
	NS_ASSERT(row.size_bytes() == plane.pitch() && plane.size_bytes() == 3 * row.size_bytes());
	NS_ASSERT(volume.size_bytes() == 2 * plane.size_bytes());

	const dev::Span3D<const int> input = volume;
	const dev::Span2D<const int> slice = plane;
	const dev::Span<const int> line = row;
	dev::MDSpan<int, dev::DExtents<size_t, 2>> mapped_plane(data, 3, 5);
	dev::MDSpan<int, dev::DExtents<size_t, 3>> mapped_volume(data, 2, 3, 5);
	const dev::Span2D<int> mapped_plane_span(mapped_plane);
	const dev::Span3D<int> mapped_volume_span(mapped_volume);

	static_assert(std::is_same_v<decltype(input[0][0]), dev::Span<const int>>);
	static_assert(std::is_same_v<decltype(input[0][0][0]), const int &>);

	NS_ASSERT(volume.width() == 5 && volume.height() == 3 && volume.depth() == 2);
	NS_ASSERT(volume.stride(0) == 15 && plane.stride(0) == 5 && row.width() == 5);
	NS_ASSERT(plane.data() == data + 15 && row.data() == data + 25);
	NS_ASSERT(input[1][2].width() == 5 && slice[2].data() == line.data());
	NS_ASSERT(mapped_plane_span.width() == 5 && mapped_plane_span.height() == 3);
	NS_ASSERT(mapped_volume_span.width() == 5 && mapped_volume_span.height() == 3 && mapped_volume_span.depth() == 2);
	NS_ASSERT(mapped_volume_span[1][2].data() == data + 25);

	volume[1][2][4] = 17;
	plane(2, 3) = 19;
	row[2] = 23;

	const int voxel[] = { 1, 2, 4 };
	const int pixel[] = { 2, 3 };

	NS_ASSERT(input(1, 2, 4) == 17 && input[voxel] == 17 && data[29] == 17);
	NS_ASSERT(slice[2][3] == 19 && slice[pixel] == 19 && data[28] == 19);
	NS_ASSERT(line[2] == 23 && data[27] == 23);

	/*****************************************************************************
	*****************************    Conversions    ******************************
	*****************************************************************************/

	[[maybe_unused]] Plane matrix = plane;
	[[maybe_unused]] Volume tensor = volume;

	dev::Span<int> flat(volume);
	dev::Span2D<int> stacked(volume);
	dev::Span3D<int> single(plane);

	NS_ASSERT(&matrix(2, 4) == &tensor(1, 2, 4));
	NS_ASSERT(flat.size() == 30 && flat[29] == 17);
	NS_ASSERT(stacked.height() == 6 && stacked[5][3] == 19);
	NS_ASSERT(single.depth() == 1 && single[0][2][2] == 23);
	NS_ASSERT(dev::Span<int>(plane).size() == 15);
	NS_ASSERT(dev::Span2D<int>(row).height() == 1 && dev::Span3D<int>(row).depth() == 1);

	auto values = ns::span_cast<float>(row);
	auto fixed = ns::span_cast<float>(dev::Span<const int, 5>(row.data(), 5));
	auto image = ns::span_cast<float>(plane);
	auto layers = ns::span_cast<float>(input);

	static_assert(std::is_same_v<decltype(fixed), dev::Span<const float, 5>>);
	static_assert(std::is_same_v<decltype(layers), dev::Span3D<const float>>);
	NS_ASSERT(values.width() == 5 && values.data() == reinterpret_cast<float*>(row.data()));
	NS_ASSERT(image.extents() == plane.extents() && layers.extents() == volume.extents());
	NS_ASSERT(layers.data() == reinterpret_cast<const float*>(input.data()));

	row = {};
	plane = nullptr;
	volume = nullptr;

	NS_ASSERT(row.data() == nullptr && row.size() == 0);
	NS_ASSERT(plane.data() == nullptr && plane.size() == 0);
	NS_ASSERT(volume.data() == nullptr && volume.size() == 0);
}


//!	@brief		Checks that chained subscripts and multidimensional indices address the same elements.
__global__ void test_dev_span_nd_kernel(dev::Span3D<int> volume, dev::Span2D<int> output)
{
	const auto x = threadIdx.x;
	const auto y = threadIdx.y;

	volume[0][y][x] = int(y * 10 + x);
	volume[1][y][x] = int(100 + y * 10 + x);

	dev::MDSpan<const int, dev::DExtents<size_t, 3>> input = volume;

	output[y][x] = input(1, y, x) - volume(0, y, x) + int(y * 5 + x);
}


void test_dev_span_nd()
{
	test_dev_span_nd_func();

	auto device = ns::Runtime::device(0);
	auto & stream = device->default_stream();

	ns::Array3D<int> volume(device->default_allocator(), 5, 3, 2);
	ns::Array2D<int> output(device->default_allocator(), 5, 3);

	static_assert(std::is_same_v<decltype(volume.cspan()), dev::Span3D<const int>>);
	static_assert(std::is_same_v<decltype(output.cspan()), dev::Span2D<const int>>);

	int result[15]{};
	int layers[30]{};

	stream.launch(test_dev_span_nd_kernel, 1, dim3(5, 3))(volume.span(), output.span());
	stream.memcpy(layers, volume.data(), 30);
	stream.memcpy(result, output.data(), 15).sync();

	for (int i = 0; i < 15; ++i)
	{
		const int value = i / 5 * 10 + i % 5;

		if (layers[i] != value || layers[15 + i] != 100 + value || result[i] != 100 + i)
			throw std::runtime_error("Incorrect multidimensional span offset");
	}
}
