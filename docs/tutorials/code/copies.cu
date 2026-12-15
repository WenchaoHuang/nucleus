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
#include <nucleus/launch_utils.cuh>
#include <nucleus/runtime.h>
#include <nucleus/stream.h>

#include <array>
#include <iostream>


int main()
{
	auto device = ns::Runtime::device(0);
	auto & stream = device->default_stream();
	auto allocator = device->default_allocator();

	const std::array<int, 3> input{ 4, 8, 15 };
	std::array<int, 8> result{};
	ns::Array<int> source(allocator, input.size());
	ns::Array<int> buffer(allocator, result.size());

	stream.memcpy(source.span(), input);
	stream.fill(buffer.span(), -1);
	stream.memcpy(buffer.subspan(2), source.cspan());
	stream.memset(buffer.subspan(6, 2), 0);
	stream.memcpy(result, buffer.cspan());
	stream.sync();

	for (int value : result)
		std::cout << value << ' ';
	std::cout << '\n';

	const std::array<int, 8> expected{ -1, -1, 4, 8, 15, -1, 0, 0 };
	return result == expected ? 0 : 1;
}
