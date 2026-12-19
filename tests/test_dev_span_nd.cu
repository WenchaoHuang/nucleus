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
	using ns::dyn;
	using Plane = dev::MDSpan<int, dev::DExtents<size_t, 2>>;
	using Volume = dev::MDSpan<int, dev::DExtents<size_t, 3>>;
	using FixedPlane = dev::Span2D<int, 5, 3>;
	using FixedVolume = dev::Span3D<int, 5, 3, 2>;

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

	static_assert(std::is_same_v<dev::Span2D<int, 5>, dev::Span2D<int, 5, ns::dynamic_extent>>);
	static_assert(std::is_same_v<dev::Span3D<int, dyn, 3>, dev::Span3D<int, ns::dynamic_extent, 3, dyn>>);
	static_assert(std::is_trivially_copyable_v<FixedPlane> && sizeof(FixedPlane) == sizeof(int *));
	static_assert(std::is_trivially_copyable_v<FixedVolume> && sizeof(FixedVolume) == sizeof(int *));
	static_assert(sizeof(dev::Span3D<int, dyn, 3>::extents_type) == 2 * sizeof(uint32_t));
	static_assert(FixedPlane::rank_dynamic() == 0 && FixedPlane::static_extent(0) == 3 && FixedPlane::static_extent(1) == 5);
	static_assert(FixedVolume::static_width == 5 && FixedVolume::static_height == 3 && FixedVolume::static_depth == 2);
	static_assert(dev::Span3D<int, dyn, 3>::rank_dynamic() == 2 && dev::Span3D<int, dyn, 3>::static_width == dyn);
	static_assert(!std::is_default_constructible_v<FixedPlane> && !std::is_default_constructible_v<FixedVolume>);
	static_assert(!std::is_constructible_v<FixedPlane, int *, int>);
	static_assert(!std::is_constructible_v<dev::Span3D<int, dyn, 3>, int *, int>);

	/*****************************************************************************
	**********************    Constructors and Observers    **********************
	*****************************************************************************/

	constexpr dev::Span<int> empty;
	constexpr dev::Span2D<int> empty_plane = nullptr;
	constexpr dev::Span3D<int> empty_volume;

	static_assert(empty.empty() && empty.width() == 0 && empty.pitch() == 0);
	static_assert(empty_plane.empty() && empty_plane.width() == 0 && empty_plane.height() == 0);
	static_assert(empty_volume.empty() && empty_volume.depth() == 0 && empty_volume.size() == 0);

	// Only the dynamic dimensions are supplied, in width, height, depth order.
	constexpr dev::Span2D<int, dyn, 3> empty_rows;
	constexpr dev::Span3D<int, 5, dyn, 2> empty_layers = nullptr;
	constexpr FixedPlane fixed_plane(nullptr);
	constexpr FixedVolume fixed_volume(nullptr);

	static_assert(empty_rows.width() == 0 && empty_rows.height() == 3 && empty_rows.empty());
	static_assert(empty_layers.width() == 5 && empty_layers.height() == 0 && empty_layers.depth() == 2);
	static_assert(fixed_plane.empty() && fixed_plane.size() == 15 && fixed_plane.pitch() == 5 * sizeof(int));
	static_assert(fixed_volume.empty() && fixed_volume.size() == 30 && fixed_volume.mapping()(1, 2, 4) == 29);
	static_assert(FixedPlane(nullptr, 5, 3).extents() == fixed_plane.extents());
	static_assert(FixedVolume(nullptr, 5, 3, 2).extents() == fixed_volume.extents());
	static_assert(dev::Span2D<int>(nullptr, 5, 3).extents() == fixed_plane.extents());
	static_assert(dev::Span2D<int, 5>(nullptr, 3).extents() == fixed_plane.extents());
	static_assert(dev::Span2D<int, dyn, 3>(nullptr, 5).extents() == fixed_plane.extents());
	static_assert(dev::Span3D<int>(nullptr, 5, 3, 2).extents() == fixed_volume.extents());
	static_assert(dev::Span3D<int, 5>(nullptr, 3, 2).extents() == fixed_volume.extents());
	static_assert(dev::Span3D<int, dyn, 3>(nullptr, 5, 2).extents() == fixed_volume.extents());
	static_assert(dev::Span3D<int, dyn, dyn, 2>(nullptr, 5, 3).extents() == fixed_volume.extents());
	static_assert(dev::Span3D<int, 5, 3>(nullptr, 2).extents() == fixed_volume.extents());
	static_assert(dev::Span3D<int, 5, dyn, 2>(nullptr, 3).extents() == fixed_volume.extents());
	static_assert(dev::Span3D<int, dyn, 3, 2>(nullptr, 5).extents() == fixed_volume.extents());
	static_assert(dev::Span3D<int, dyn, 3>(nullptr, 5, 3, 2).extents() == fixed_volume.extents());
	static_assert(dev::Span2D<int, 0, 3>(nullptr).size() == 0);

	// Multiply the extents in size_t even though each dimension fits in uint32_t.
	constexpr dev::Span2D<int> large_plane(nullptr, 65536, 65536);
	constexpr dev::Span3D<int> large_volume(nullptr, 65536, 65536, 2);
	constexpr dev::Span2D<uint32_t> wide_row(nullptr, 1u << 30, 1);

	static_assert(wide_row.pitch() == (size_t{ 1 } << 32));
	static_assert(large_plane.size() == size_t{ 65536 } * 65536);
	static_assert(large_volume.stride(0) == large_plane.size());
	static_assert(dev::Span3D<int, 65536, 65536>(nullptr, 2).stride(0) == large_plane.size());
	static_assert(large_volume.size() == 2 * large_plane.size());
	static_assert(large_volume.mapping()(1, 2, 3) == large_plane.size() + 2 * 65536 + 3);

	constexpr auto large_box = large_volume.subspan<4, dyn, 1>(2, 3, 1, 5);
	static_assert(large_box.data_handle() == nullptr && large_box.stride(0) == large_plane.size());
	static_assert(large_box.extent(0) == 1 && large_box.extent(1) == 5 && large_box.extent(2) == 4);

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

	FixedVolume voxels(data);
	const dev::Span3D<const int, 5, dyn, 2> mixed = voxels;

	static_assert(std::is_same_v<decltype(voxels[0]), FixedPlane>);
	static_assert(std::is_same_v<decltype(voxels[0][0]), dev::Span<int, 5>>);
	static_assert(std::is_same_v<decltype(mixed[0]), dev::Span2D<const int, 5>>);
	static_assert(std::is_same_v<decltype(mixed[0][0]), dev::Span<const int, 5>>);
	static_assert(std::is_same_v<decltype(mixed[0][0][0]), const int &>);
	NS_ASSERT(voxels[1][2].data() == data + 25 && mixed[1][2][4] == 17);
	NS_ASSERT(&mixed(1, 2, 3) == &voxels[1][2][3] && mixed[voxel] == 17);

	/*****************************************************************************
	*******************************    Subspans    *******************************
	*****************************************************************************/

	// The subspan starts at (x, y) but retains the parent's (y, x) index order.
	auto tile = plane.subspan(2, 1, 3, 2);
	auto fixed_tile = voxels[1].subspan<3, 2>(2, 1);
	auto tail = slice.subspan<dyn, 2>(2, 1);

	static_assert(std::is_same_v<decltype(tile), dev::MDSpan<int, dev::DExtents<size_t, 2>, dev::LayoutStride>>);
	static_assert(std::is_same_v<decltype(fixed_tile), dev::MDSpan<int, dev::Extents<size_t, 2, 3>, dev::LayoutStride>>);
	static_assert(!std::is_constructible_v<dev::Span2D<int>, decltype(tile)>);
	static_assert(std::is_same_v<decltype(tail(0, 0)), const int &>);
	static_assert(decltype(tail)::static_extent(0) == 2 && decltype(tail)::static_extent(1) == dyn);
	NS_ASSERT(tile.data_handle() == data + 22 && tile.stride(0) == 5 && tile.stride(1) == 1);
	NS_ASSERT(tile.size() == 6 && tile.mapping().required_span_size() == 8 && !tile.is_exhaustive());
	NS_ASSERT(fixed_tile.mapping() == tile.mapping() && tail.mapping() == tile.mapping());
	NS_ASSERT(&tile(1, 2) == &plane(2, 4) && tail(1, 2) == 17);
	NS_ASSERT(plane.subspan(1, 0, dyn, 2).extent(1) == 4);
	NS_ASSERT(plane.subspan(5, 3).empty() && plane.subspan(5, 3).data_handle() == data + 30);

	auto box = volume.subspan(1, 1, 0, 3, 2, 2);
	auto fixed_box = mixed.subspan<3, 2, 2>(1, 1, 0);
	auto nested = box.subspan<2, dyn, 1>(1, 0, 1, 2);
	auto full_sizes = box.subspan<2, dyn, 1>(1, 0, 1, 2, 2, 1);

	static_assert(std::is_same_v<decltype(fixed_box), dev::MDSpan<const int, dev::Extents<size_t, 2, 2, 3>, dev::LayoutStride>>);
	static_assert(decltype(nested)::rank_dynamic() == 1 && decltype(nested)::static_extent(1) == dyn);
	NS_ASSERT(box.data_handle() == data + 6 && box.mapping() == fixed_box.mapping());
	NS_ASSERT(box.stride(0) == 15 && box.stride(1) == 5 && box.stride(2) == 1);
	NS_ASSERT(box.size() == 12 && box.mapping().required_span_size() == 23);
	NS_ASSERT(nested.data_handle() == data + 22 && nested(0, 1, 1) == 19);
	NS_ASSERT(full_sizes.mapping() == nested.mapping() && full_sizes.data_handle() == nested.data_handle());
	NS_ASSERT(&nested(0, 1, 0) == &fixed_box(1, 1, 1));
	NS_ASSERT(volume.subspan(1, 1, 1).size() == 8 && volume.subspan(1, 1, 1, 0, 1, 1).empty());

	/*****************************************************************************
	*****************************    Conversions    ******************************
	*****************************************************************************/

	[[maybe_unused]] Plane matrix = plane;
	[[maybe_unused]] Volume tensor = volume;

	static_assert(std::is_convertible_v<FixedPlane, dev::Span2D<const int, 5>>);
	static_assert(std::is_convertible_v<FixedVolume, dev::Span3D<int>>);
	static_assert(std::is_convertible_v<dev::MDSpan<int, dev::Extents<size_t, 3, 5>>, FixedPlane>);
	static_assert(std::is_convertible_v<FixedVolume, dev::MDSpan<const int, dev::Extents<size_t, 2, 3, 5>>>);
	static_assert(std::is_constructible_v<FixedPlane, dev::Span2D<int, 5>> && !std::is_convertible_v<dev::Span2D<int, 5>, FixedPlane>);
	static_assert(std::is_constructible_v<FixedVolume, Volume> && !std::is_convertible_v<Volume, FixedVolume>);
	static_assert(!std::is_constructible_v<FixedPlane, dev::Span2D<int, 6>>);
	static_assert(!std::is_constructible_v<FixedPlane, dev::MDSpan<int, dev::Extents<size_t, 5, 3>>>);
	static_assert(!std::is_constructible_v<FixedVolume, dev::Span3D<int, dyn, dyn, 3>>);
	static_assert(!std::is_constructible_v<FixedVolume, decltype(mixed)>);
	static_assert(!std::is_constructible_v<FixedPlane, dev::Span<int, 5>>);
	static_assert(!std::is_constructible_v<FixedPlane, FixedVolume>);
	static_assert(!std::is_constructible_v<FixedVolume, FixedPlane>);
	static_assert(!std::is_constructible_v<dev::Span<int, 14>, FixedPlane>);

	const dev::Span<const int, 30> fixed_flat(voxels);
	dev::Span2D<int, 5, 6> fixed_stack(voxels);
	dev::Span3D<int, 5, 3, 1> fixed_single(voxels[1]);

	NS_ASSERT(fixed_flat[29] == 17 && fixed_stack[5][3] == 19 && fixed_single[0][2][2] == 23);
	NS_ASSERT(FixedVolume(tensor)[1][2].data() == FixedPlane(plane)[2].data());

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
	auto fixed_image = ns::span_cast<float>(voxels[1]);
	auto mixed_layers = ns::span_cast<float>(mixed);

	static_assert(std::is_same_v<decltype(fixed), dev::Span<const float, 5>>);
	static_assert(std::is_same_v<decltype(layers), dev::Span3D<const float>>);
	static_assert(std::is_same_v<decltype(fixed_image), dev::Span2D<float, 5, 3>>);
	static_assert(std::is_same_v<decltype(mixed_layers), dev::Span3D<const float, 5, dyn, 2>>);
	NS_ASSERT(fixed_image.data() == reinterpret_cast<float*>(data + 15) && mixed_layers.extents() == volume.extents());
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


//!	@brief		Passes a fully static volume and a partial shape by value to a kernel.
__global__ void test_dev_span_nd_fixed_kernel(dev::Span3D<const int, 5, 3, 2> volume, dev::Span2D<int, ns::dyn, 3> output)
{
	const auto x = threadIdx.x;
	const auto y = threadIdx.y;

	output[y][x] += volume[1][y][x];
}


//!	@brief		Writes a host-selected rectangle and a device-selected box with distinct row and plane strides.
__global__ void test_dev_subspan_kernel(dev::MDSpan<int, dev::Extents<size_t, 2, 3>, dev::LayoutStride> tile, dev::Span3D<int> volume)
{
	const auto x = threadIdx.x;
	const auto y = threadIdx.y;
	const auto z = threadIdx.z;
	auto box = volume.subspan<3, ns::dyn, 2>(2, 1, 1, 2);

	box(z, y, x) = int(100 * z + 10 * y + x);
	if (z == 0)
		tile(y, x) = int(10 * y + x);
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
	static_assert(std::is_same_v<decltype(std::as_const(volume).span<5, 3>()), dev::Span3D<const int, 5, 3>>);
	static_assert(std::is_same_v<decltype(std::as_const(output).span<5, 3>()), dev::Span2D<const int, 5, 3>>);
	static_assert(!std::is_convertible_v<ns::Array2D<int> &, dev::Span2D<int, 5>>);
	static_assert(!std::is_convertible_v<const ns::Array3D<int> &, dev::Span3D<const int, 5, 3, 2>>);

	int result[15]{};
	int layers[30]{};

	stream.launch(test_dev_span_nd_kernel, 1, dim3(5, 3))(volume, output);
	stream.launch(test_dev_span_nd_fixed_kernel, 1, dim3(5, 3))(volume.cspan<5, 3, 2>(), output.span<ns::dyn, 3>());
	stream.memcpy(layers, volume.data(), 30);
	stream.memcpy(result, output.data(), 15).sync();

	for (int i = 0; i < 15; ++i)
	{
		const int value = i / 5 * 10 + i % 5;

		if (layers[i] != value || layers[15 + i] != 100 + value || result[i] != 200 + value + i)
			throw std::runtime_error("Incorrect multidimensional span offset");
	}

	// Read back both arrays to detect writes outside the selected regions.
	ns::Array3D<int> grid(device->default_allocator(), 7, 4, 4);
	int cells[4][4][7]{};

	stream.fill(output.span(), -1).fill(grid.span(), -1);
	stream.launch(test_dev_subspan_kernel, 1, dim3(3, 2, 2))(output.subspan<3, 2>(1, 1), grid);
	stream.memcpy(result, output.data(), output.size());
	stream.memcpy(&cells[0][0][0], grid.data(), grid.size()).sync();

	for (int y = 0; y < 3; ++y)
		for (int x = 0; x < 5; ++x)
		{
			const int expected = y >= 1 && x >= 1 && x < 4 ? 10 * (y - 1) + x - 1 : -1;

			if (result[5 * y + x] != expected)
				throw std::runtime_error("Incorrect 2D subspan write");
		}

	for (int z = 0; z < 4; ++z)
		for (int y = 0; y < 4; ++y)
			for (int x = 0; x < 7; ++x)
			{
				const bool inside = z >= 1 && z < 3 && y >= 1 && y < 3 && x >= 2 && x < 5;
				const int expected = inside ? 100 * (z - 1) + 10 * (y - 1) + x - 2 : -1;

				if (cells[z][y][x] != expected)
					throw std::runtime_error("Incorrect 3D subspan write");
			}
}
