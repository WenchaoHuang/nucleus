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

#include <vector>
#include <nucleus/array.h>
#include <nucleus/graph.h>
#include <nucleus/device.h>
#include <nucleus/stream.h>
#include <nucleus/runtime.h>
#include <nucleus/array_2d.h>
#include <nucleus/array_3d.h>

/*********************************************************************************
********************************    test_array    ********************************
*********************************************************************************/

static void test(dev::Span<int> a, dev::Span2D<const float> b, dev::Span3D<float> c)
{
}


//!	@brief		Same-type copies, including a change of layout, are available from ordinary C++.
static void test_array_copy()
{
	auto device = ns::Runtime::device(0);
	auto allocator = device->default_allocator();
	ns::Stream stream(device);
	ns::Array2D<int> src(allocator, 4, 3);
	ns::Array2D<int> dst(allocator, 5, 3);
	ns::Array<int> packed(allocator, 6);
	const int values[] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
	int result[15]{};
	int transposed[6]{};

	using Columns = dev::MDSpan<int, dev::Extents<size_t, 2, 3>, dev::LayoutLeft>;
	stream.copy(src.data(), values, 12).memset(dst.span(), 0);
	stream.copy(dst.subspan(1, 1), src.csubspan<3, 2>(1, 0));
	stream.copy(Columns(packed.data()), dst.csubspan(1, 1, 3, 2));
	stream.copy(result, dst.data(), 15).copy(transposed, packed.cspan()).sync();

	const int expected[] = { 0, 0, 0, 0, 0, 0, 2, 3, 4, 0, 0, 6, 7, 8, 0 };
	const int columns[] = { 2, 6, 3, 7, 4, 8 };
	for (size_t i = 0; i < 15; ++i)
		assert(result[i] == expected[i]);
	for (size_t i = 0; i < 6; ++i)
		assert(transposed[i] == columns[i]);

	// Change one graph node between a linear copy, pitched copies and a layout conversion.
	using Shape = dev::Extents<size_t, 2, 3>;
	using View = dev::MDSpan<int, Shape, dev::LayoutStride>;
	ns::Graph graph;
	auto replay = [&](size_t row_stride, size_t column_stride, bool immediate)
	{
		if (immediate)
			graph.restart(stream);
		else
			graph.restart();

		auto clear = graph.memset(dst.span(), 0);
		View view(dst.data(), View::mapping_type({}, { row_stride, column_stride }));
		graph.copy(view, dev::MDSpan<const int, Shape>(src.data()), { clear });
		graph.execute(stream);
		stream.copy(result, dst.data(), 15).sync();

		int reference[15]{};
		for (size_t y = 0; y < 2; ++y)
			for (size_t x = 0; x < 3; ++x)
				reference[y * row_stride + x * column_stride] = values[y * 3 + x];

		for (size_t i = 0; i < 15; ++i)
			assert(result[i] == reference[i]);
	};

	replay(3, 1, false);
	replay(4, 1, false);
	replay(5, 1, false);
	replay(1, 2, false);
	replay(1, 2, true);
	replay(3, 1, false);
}


void test_array()
{
	test_array_copy();

	auto device	   = ns::Runtime::device(0);
	auto allocator = device->default_allocator();

	ns::Array<int>			 array0;
	ns::Array<int>			 array01(100);
	ns::Array<int>			 array02(allocator);
	ns::Array<int>			 array03(allocator, 100);
	ns::Array<int>			 array11 = std::move(array01);
	dev::Span<int>			 span0	 = array11.span();
	dev::Span<const int>	 span1	 = array11.cspan();
	dev::Span<const int, 10> span2	 = array11.cspan<10>();
	dev::Span<int, 10>		 span3	 = array11.span<10>();
	dev::Span<int>			 span4	 = array11.subspan(10);
	dev::Span<int>			 span5	 = array11.subspan(10, 10);
	dev::Span<const int>	 span6	 = array11.csubspan(10, 10);
	dev::Span<const int>	 span7	 = array11.csubspan(10);
	dev::Span<const int, 10> span8	 = array11.csubspan<10>(10, 10);
	dev::Span<const int, 10> span9	 = array11.csubspan<10>(10);

	ns::Array2D<float> array2;
	ns::Array2D<float> array3(allocator, 100, 100);
	ns::Array2D<float> array33 = std::move(array3);

	ns::Array3D<float> array4;
	ns::Array3D<float> array5(allocator, 100, 100, 100);
	ns::Array3D<float> array55 = std::move(array5);

	static_assert(!std::is_base_of_v<dev::Span2D<float>, ns::Array2D<float>>);
	static_assert(!std::is_base_of_v<dev::Span3D<float>, ns::Array3D<float>>);
	static_assert(std::is_convertible_v<ns::Array2D<float> &, dev::Span2D<float>>);
	static_assert(std::is_convertible_v<ns::Array3D<float> &, dev::Span3D<float>>);
	static_assert(std::is_convertible_v<const ns::Array2D<float> &, dev::Span2D<const float>>);
	static_assert(std::is_convertible_v<const ns::Array3D<float> &, dev::Span3D<const float>>);
	static_assert(!std::is_constructible_v<dev::Span2D<float>, const ns::Array2D<float> &>);
	static_assert(!std::is_constructible_v<dev::Span3D<float>, const ns::Array3D<float> &>);
	static_assert(!std::is_constructible_v<dev::Span2D<float>, ns::Array2D<float> &&>);
	static_assert(!std::is_constructible_v<dev::Span3D<float>, ns::Array3D<float> &&>);
	static_assert(std::is_same_v<decltype(array3.span()), dev::Span2D<float>>);
	static_assert(std::is_same_v<decltype(std::as_const(array3).span()), dev::Span2D<const float>>);
	static_assert(std::is_same_v<decltype(array5.span()), dev::Span3D<float>>);
	static_assert(std::is_same_v<decltype(std::as_const(array5).span()), dev::Span3D<const float>>);

	ns::Array<int>	 array1Default(100);
	ns::Array2D<int> array2Default(100, 100);
	ns::Array3D<int> array3Default(100, 100, 100);

	std::vector<ns::Array<int>> arrArray0;
	std::vector<ns::Array<int>> arrArray1(200);

	arrArray1[0] = ns::Array<int>(allocator, 10);
	arrArray1.resize(20);

	assert(array0.empty());
	assert(array01.empty());
	assert(!array11.empty());
	assert(arrArray1[0].size() == 10);
	assert(array1Default.allocator() == ns::Runtime::default_allocator());
	assert(array2Default.allocator() == ns::Runtime::default_allocator());
	assert(array3Default.allocator() == ns::Runtime::default_allocator());

	if (!array11.empty())
	{
		assert(array11.size() == 100);
		assert(array11.size_bytes() == 100 * sizeof(int));
		assert(array11.allocator() != nullptr);
		array11 = ns::Array<int>(allocator, 200);
		array11 = ns::Array<int>(300);
		array11 = ns::Array<int>(300);
		array11.cspan<10>();
		array11.span<10>();
		array11.release();
		array11.span();
		assert(array11.data() == nullptr);
	}

	if (!array33.empty())
	{
		assert(&array33[0][2] == array33.data() + 2);

		assert(array33.size() == 100 * 100);
		assert(array33.bytes() == 100 * 100 * sizeof(float));
		assert(array33.width() == 100);
		assert(array33.pitch() == 100 * sizeof(float));
		assert(array33.height() == 100);
		assert(array33.allocator() == allocator);
		array33.resize(allocator, 200, 400);
		auto view = array33.mdspan();
		array33.reshape(100, 800);
		assert(array33.data() == view.data_handle());
		assert(array33.span().extent(0) == 800 && array33.span().stride(0) == 100);
		assert(view.extent(0) == 400 && view.extent(1) == 200);
		array33.resize(400, 200);
		assert(array33.data() == view.data_handle() && array33.mdspan().extent(1) == 400);
		array33.clear();
		assert(array33.data() == nullptr && array33.mdspan().empty());
	}

	if (!array55.empty())
	{
		assert(&array55[0][0][0] == array55.data());

		assert(array55.size() == 100 * 100 * 100);
		assert(array55.bytes() == 100 * 100 * 100 * sizeof(float));
		assert(array55.width() == 100);
		assert(array55.pitch() == 100 * sizeof(float));
		assert(array55.depth() == 100);
		assert(array55.height() == 100);
		assert(array55.allocator() == allocator);
		array55.resize(allocator, 200, 400, 500);
		auto view = array55.mdspan();
		array55.reshape(200, 500, 400);
		assert(array55.data() == view.data_handle());
		assert(array55.span().extent(0) == 400 && array55.span().stride(0) == 200 * 500);
		assert(view.extent(0) == 500 && view.extent(1) == 400);
		array55.resize(500, 200, 300);
		assert(array55.depth() == 300 && array55.mdspan().stride(1) == 500);
		array55.clear();
		assert(array55.data() == nullptr && array55.mdspan().empty());
	}

	// Moving and swapping arrays must transfer the shape together with the allocation.
	assert(array3.empty() && array3.size() == 0);
	assert(array5.empty() && array5.size() == 0);
	array2.resize(allocator, 3, 2);
	array4.resize(allocator, 5, 3, 2);

	dev::Span2D<float> plane = array2;
	dev::Span3D<float> volume = array4;
	const dev::Span2D<const float> input2 = std::as_const(array2);
	const dev::Span3D<const float> input3 = std::as_const(array4);

	static_assert(std::is_same_v<decltype(std::as_const(array2).data()), const float *>);
	static_assert(std::is_same_v<decltype(std::as_const(array4).data()), const float *>);
	static_assert(std::is_same_v<decltype(std::as_const(array2)[0][0]), const float &>);
	static_assert(std::is_same_v<decltype(std::as_const(array4)[0][0][0]), const float &>);
	assert(input2.data() == plane.data() && input2.size_bytes() == array2.size_bytes());
	assert(input3.data() == volume.data() && input3.size_bytes() == array4.size_bytes());
	assert(array2.extent(0) == 2 && array2.stride(0) == 3);
	assert(array4.extent(0) == 2 && array4.stride(0) == 15);
	assert(&array2(1, 2) == &input2[1][2] && &array2(1, 2) == array2.data() + 5);
	assert(&array4(1, 2, 4) == &input3[1][2][4] && &array4(1, 2, 4) == array4.data() + 29);

	auto tile = array2.subspan<2, 2>(1, 0);
	auto box = array4.subspan<ns::dyn, 2, ns::dyn>(2, 1, 0, 3, 2);

	static_assert(std::is_same_v<decltype(tile(0, 0)), float &>);
	static_assert(std::is_same_v<decltype(box(0, 0, 0)), float &>);
	static_assert(std::is_same_v<decltype(std::as_const(array2).subspan(1, 0)(0, 0)), const float &>);
	static_assert(std::is_same_v<decltype(std::as_const(array4).subspan(2, 1, 0)(0, 0, 0)), const float &>);
	assert(tile.data_handle() == array2.data() + 1 && tile.mapping() == array2.csubspan(1, 0).mapping());
	assert(box.data_handle() == array4.data() + 7 && box.mapping() == array4.csubspan(2, 1, 0, 3, 2, 2).mapping());

	test(array11, array2, array4);

	array33 = std::move(array2);
	array55 = std::move(array4);
	assert(array2.empty() && array2.size() == 0);
	assert(array4.empty() && array4.size() == 0);

	array33.swap(array2);
	array55.swap(array4);
	assert(array33.empty() && array33.size() == 0);
	assert(array55.empty() && array55.size() == 0);
	assert(array2.data() == plane.data() && array2.extents() == plane.extents());
	assert(array4.data() == volume.data() && array4.extents() == volume.extents());

	auto flat2 = array2.release_array();
	auto flat3 = array4.release_array();
	assert(flat2.data() == plane.data() && flat2.size() == 6);
	assert(flat3.data() == volume.data() && flat3.size() == 30);
	assert(array2.empty() && array2.size() == 0);
	assert(array4.empty() && array4.size() == 0);

	assert(array2.width() == 0 && array2.height() == 0);
	assert(array4.width() == 0 && array4.height() == 0 && array4.depth() == 0);
}
