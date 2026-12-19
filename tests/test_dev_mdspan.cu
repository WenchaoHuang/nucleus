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
*****************************    test_dev_mdspan    ******************************
*********************************************************************************/

// A default view must support static initialization in constant memory.
__constant__ dev::MDSpan<const int, dev::DExtents<size_t, 2>> d_const_mdspan;


namespace
{
	//!	@brief		Exercises a stateful accessor whose first element starts at a nonzero offset.
	struct OffsetAccessor : dev::DefaultAccessor<int>
	{
		size_t	base;

		//!	@brief		Starts the view at the given element offset.
		NS_CUDA_CALLABLE explicit constexpr OffsetAccessor(size_t offset) noexcept : base(offset) {}

		//!	@brief		Applies the stored offset before accessing the mapped element.
		NS_CUDA_CALLABLE constexpr reference access(data_handle_type data, size_t i) const noexcept { return data[base + i]; }
	};
}


//!	@brief		Checks the device view interface with local storage and constant expressions.
NS_CUDA_CALLABLE void test_dev_mdspan_func()
{
	using Fixed = dev::Extents<size_t, 2, 3>;
	using Dynamic = dev::DExtents<size_t, 2>;
	using Mixed = dev::Extents<int, ns::dynamic_extent, 3, ns::dynamic_extent>;

	/*****************************************************************************
	*******************************    Extents    ********************************
	*****************************************************************************/

	static_assert(std::is_empty_v<Fixed>);
	static_assert(sizeof(Mixed) == 2 * sizeof(int));
	static_assert(std::is_same_v<Dynamic, dev::Extents<size_t, ns::dynamic_extent, ns::dynamic_extent>>);
	static_assert(std::is_convertible_v<Fixed, Dynamic>);
	static_assert(!std::is_convertible_v<Dynamic, Fixed>);
	static_assert(!std::is_constructible_v<Fixed, dev::Extents<size_t, 3, 2>>);
	static_assert(!std::is_constructible_v<Fixed, Mixed>);
	static_assert(!std::is_constructible_v<Mixed, int>);

	constexpr Mixed shape(2, 4);

	static_assert(shape.rank() == 3 && shape.rank_dynamic() == 2);
	static_assert(shape.static_extent(0) == ns::dynamic_extent && shape.static_extent(1) == 3);
	static_assert(shape.extent(0) == 2 && shape.extent(1) == 3 && shape.extent(2) == 4);
	static_assert(shape == Mixed(2, 3, 4));
	constexpr int sizes_3d[] = { 2, 4 };
	static_assert(shape == Mixed(sizes_3d));
	static_assert(shape == dev::Extents(2, 3, 4));
	static_assert(shape != Fixed());
	static_assert(Mixed().extent(1) == 3 && Mixed().extent(2) == 0);

	/*****************************************************************************
	**********************    Constructors and Observers    **********************
	*****************************************************************************/

	using Matrix = dev::MDSpan<int, Fixed>;
	using Input = dev::MDSpan<const int, Dynamic>;

	static_assert(std::is_trivially_copyable_v<Matrix>);
	static_assert(sizeof(Matrix) == sizeof(int *));
	static_assert(!std::is_default_constructible_v<Matrix>);
	static_assert(std::is_convertible_v<Matrix, Input>);
	static_assert(!std::is_constructible_v<Matrix, Input>);
	static_assert(!std::is_constructible_v<Matrix, int *, int>);
	static_assert(!std::is_constructible_v<Input, const int *>);
	static_assert(!std::is_constructible_v<Matrix, dev::MDSpan<int, Fixed, dev::LayoutLeft>>);

	constexpr Input empty;
	static_assert(empty.empty() && empty.size() == 0 && empty.data_handle() == nullptr);
	static_assert(empty.mapping().required_span_size() == 0);

	int data[24]{};

	// A rank-zero view refers to one scalar. A zero-length dimension gives an empty view.
	dev::MDSpan scalar(data + 1);
	dev::MDSpan vector(data);
	dev::MDSpan zero(data, 3, 0, 4);

	static_assert(decltype(scalar)::rank() == 0);
	static_assert(decltype(vector)::static_extent(0) == 24);
	NS_ASSERT(scalar.size() == 1 && !scalar.empty() && scalar.mapping().required_span_size() == 1);
	NS_ASSERT(zero.empty() && zero.mapping().required_span_size() == 0 && zero.data_handle() == data);

	scalar() = 11;
	NS_ASSERT(vector[1] == 11);

	/*****************************************************************************
	****************************    Packed Layouts    ****************************
	*****************************************************************************/

	const Matrix rows(data);
	Input input = rows;
	dev::MDSpan<int, Fixed, dev::LayoutLeft> columns(data);

	static_assert(Matrix::is_always_unique() && Matrix::is_always_exhaustive() && Matrix::is_always_strided());
	static_assert(std::is_same_v<decltype(input(0, 0)), const int &>);
	static_assert(std::is_same_v<decltype(rows(0, 0)), int &>);
	NS_ASSERT(input.size() == 6 && input.data_handle() == data);
	NS_ASSERT(input.extents() == rows.extents() && input.mapping() == rows.mapping());
	NS_ASSERT(rows.stride(0) == 3 && rows.stride(1) == 1);
	NS_ASSERT(columns.stride(0) == 1 && columns.stride(1) == 2);
	NS_ASSERT(input.accessor().offset(data, 3) == &rows(1, 0));

	rows(1, 0) = 12;
	columns(0, 2) = 13;

	NS_ASSERT(data[3] == 12 && input(1, 0) == 12 && data[4] == 13);

	// Compare mixed extents with both packing orders across the entire index space.
	dev::MDSpan volume(data, shape);
	dev::MDSpan<int, Mixed, dev::LayoutLeft> transposed(data, 2, 4);

	for (int z = 0; z < 2; ++z)
		for (int y = 0; y < 3; ++y)
			for (int x = 0; x < 4; ++x)
			{
				NS_ASSERT(&volume(z, y, x) == data + (z * 3 + y) * 4 + x);
				NS_ASSERT(&transposed(z, y, x) == data + (x * 3 + y) * 2 + z);
			}

	/*****************************************************************************
	***************************    Explicit Strides    ***************************
	*****************************************************************************/

	using Mapping = dev::LayoutStride::mapping<Dynamic>;

	constexpr Mapping padded(Dynamic(2, 3), { 5, 1 });
	constexpr Mapping packed = dev::LayoutLeft::mapping<Fixed>();

	static_assert(padded.required_span_size() == 8 && padded(1, 2) == 7);
	static_assert(padded.strides()[0] == 5 && padded.strides()[1] == 1);
	static_assert(!padded.is_always_exhaustive() && !padded.is_exhaustive());
	static_assert(packed.is_exhaustive() && packed.stride(1) == 2);
	static_assert(Mapping(Dynamic(2, 0), { 5, 1 }).required_span_size() == 0);

	dev::MDSpan strided(data, padded);
	dev::MDSpan<const int, Dynamic, dev::LayoutStride> read_only = strided;

	strided(1, 2) = 15;
	NS_ASSERT(read_only.size() == 6 && read_only(1, 2) == 15 && data[7] == 15);
	NS_ASSERT(read_only.is_unique() && read_only.is_strided() && !read_only.is_exhaustive());

	// Taking a subspan never repacks padded or column-major storage.
	auto tile = read_only.subspan<2, 2>(1, 0);
	auto column_tile = columns.subspan<2>(1, 0, 2);
	auto box = transposed.subspan<ns::dyn, 2, ns::dyn>(1, 1, 0, 3, 2);

	static_assert(std::is_same_v<decltype(box)::extents_type, dev::Extents<int, ns::dyn, 2, ns::dyn>>);
	NS_ASSERT(tile.stride(0) == 5 && tile(1, 1) == 15);
	NS_ASSERT(column_tile.stride(1) == 2 && &column_tile(1, 1) == &columns(1, 2));
	NS_ASSERT(box.stride(2) == 6 && box.stride(1) == 2 && box.stride(0) == 1);
	NS_ASSERT(&box(1, 1, 2) == &transposed(1, 2, 3));

	/*****************************************************************************
	********************    Index Sequences and Accessors    *********************
	*****************************************************************************/

	int sizes[] = { 2, 3 };
	int indices[] = { 1, 2 };

	dev::MDSpan matrix(data, sizes);
	dev::MDSpan shifted(data, rows.mapping(), OffsetAccessor(1));

	static_assert(!std::is_constructible_v<decltype(shifted), int *, Fixed>);
	static_assert(!std::is_constructible_v<decltype(shifted), int *, Matrix::mapping_type>);

	matrix[indices] = 16;
	shifted[dev::Span<const int, 2>(indices)] = 17;

	NS_ASSERT(data[5] == 16 && data[6] == 17);
	NS_ASSERT(shifted.accessor().base == 1);
	NS_ASSERT(shifted.subspan(1, 0).accessor().base == 1 && shifted.subspan(1, 0)(1, 1) == 17);
}


namespace
{
	using Plane = dev::DExtents<size_t, 2>;
	using Volume = dev::DExtents<size_t, 3>;
	using FixedPlane = dev::MDSpan<int, dev::Extents<size_t, 2, 3>>;
	using Padded = dev::MDSpan<int, Plane, dev::LayoutStride>;


	//!	@brief		Reads a packed volume and writes both packed and padded rows.
	__global__ void test_mdspan_kernel(dev::MDSpan<const int, Volume> input, FixedPlane output, Padded padded)
	{
		// Reinterpret the first plane in column-major order and copy the second one.
		const size_t dims[] = { input.extent(1), input.extent(2) };
		const size_t indices[] = { threadIdx.y, threadIdx.x };

		const Plane shape(dev::Span<const size_t, 2>{ dims });
		dev::MDSpan<const int, Plane> read_only = output;
		dev::MDSpan column_major(input.data_handle(), dev::LayoutLeft::mapping<Plane>(shape));

		output[dev::Span<const size_t, 2>(indices)] = input(1, threadIdx.y, threadIdx.x);

		padded(threadIdx.y, threadIdx.x) = read_only(threadIdx.y, threadIdx.x) + column_major(threadIdx.y, threadIdx.x);
	}
}


void test_dev_mdspan()
{
	// Exercise the CUDA-callable interface with local storage before launching the kernel.
	test_dev_mdspan_func();

	auto device = ns::Runtime::device(0);
	auto & stream = device->default_stream();

	ns::Array3D<int> input(device->default_allocator(), 3, 2, 2);
	ns::Array2D<int> output(device->default_allocator(), 3, 2);
	ns::Array<int> storage(device->default_allocator(), 10);

	const auto & source = input;
	const auto & result = output;

	static_assert(std::is_same_v<decltype(source.mdspan()), dev::MDSpan<const int, Volume>>);
	static_assert(std::is_same_v<decltype(result.mdspan()), dev::MDSpan<const int, Plane>>);
	static_assert(std::is_trivially_copyable_v<Padded>);

	// Preserve two padding elements after each logical row.
	const int values[] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
	const int initial[] = { 0, 0, 0, -1, -1, 0, 0, 0, -1, -1 };
	int packed[6]{};
	int padded[10]{};

	Padded view(storage.data(), Padded::mapping_type(Plane(2, 3), { 5, 1 }));

	stream.copy(input.data(), values, 12);
	stream.copy(storage.data(), initial, 10);
	stream.launch(test_mdspan_kernel, 1, dim3(3, 2))(source.mdspan(), FixedPlane(output.mdspan()), view);
	stream.copy(packed, result.mdspan().data_handle(), 6);
	stream.copy(padded, storage.data(), 10).sync();

	for (size_t i = 0; i < 6; ++i)
		if (packed[i] != values[6 + i])
			throw std::runtime_error("Incorrect packed device mdspan result");

	// Compare with direct row-major and column-major offsets, including untouched padding.
	for (size_t y = 0; y < 2; ++y)
		for (size_t x = 0; x < 5; ++x)
		{
			const int expected = x < 3 ? values[6 + y * 3 + x] + values[x * 2 + y] : -1;

			if (padded[y * 5 + x] != expected)
				throw std::runtime_error("Incorrect strided device mdspan result");
		}

	// A stateful accessor must also be honored on a packed mapping.
	dev::MDSpan shifted(storage.data(), output.mdspan().mapping(), OffsetAccessor(2));
	stream.fill(storage.span(), -1).fill(shifted, 42);
	stream.copy(shifted.subspan(1, 0), result.csubspan(0, 0, 2, 2));
	stream.copy(output.span(), shifted);
	stream.copy(packed, output.data(), 6).copy(padded, storage.data(), 10).sync();

	const int expected[] = { -1, -1, 42, 7, 8, 42, 10, 11, -1, -1 };
	for (size_t i = 0; i < 10; ++i)
		if (padded[i] != expected[i] || (i < 6 && packed[i] != expected[i + 2]))
			throw std::runtime_error("Incorrect copy or fill with a custom accessor");
}
