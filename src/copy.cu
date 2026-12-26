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

#include "launch_utils.cuh"

namespace NS_NAMESPACE::kernel
{
	//!	@brief		Copies individual object representations when pitches cannot describe both layouts.
	__global__ void copy_strided_bytes(byte * dst, const byte * src, detail::CopyRegion region, size_t element_size)
	{
		const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

		if (i >= region.extent[0] * region.extent[1] * region.extent[2])
			return;

		const size_t x = i % region.extent[0];
		const size_t y = i / region.extent[0] % region.extent[1];
		const size_t z = i / region.extent[0] / region.extent[1];
		const size_t dst_offset = x * region.dst_stride[0] + y * region.dst_stride[1] + z * region.dst_stride[2];
		const size_t src_offset = x * region.src_stride[0] + y * region.src_stride[1] + z * region.src_stride[2];

		::memcpy(dst + dst_offset * element_size, src + src_offset * element_size, element_size);
	}
}


// A graph supplies a dependency list to the same transfer or kernel selected for a stream.
template<typename Target, typename... Dependencies>
static decltype(auto) copy_strided(Target & target, void * dst, const void * src, const NS_NAMESPACE::detail::CopyRegion & region, size_t element_size, Dependencies... dependencies)
{
	const size_t count = region.extent[0] * region.extent[1] * region.extent[2];

	if (count == 0)
	{
		if constexpr (std::is_same_v<Target, NS_NAMESPACE::Stream>)
			return target;
		else
			return target.barrier(dependencies...);
	}

	// Ignore singleton axes and merge dimensions that are contiguous in both views.
	size_t axes[3];
	size_t rank = 0;
	size_t width = 1;

	for (size_t i = 0; i < 3; ++i)
	{
		if (region.extent[i] == 1)
			continue;

		size_t j = rank++;

		while (j > 0 && region.src_stride[axes[j - 1]] > region.src_stride[i])
		{
			axes[j] = axes[j - 1];

			--j;
		}
		axes[j] = i;
	}

	size_t first = 0;

	while (first < rank && region.src_stride[axes[first]] == width && region.dst_stride[axes[first]] == width)
	{
		width *= region.extent[axes[first++]];
	}

	if (first == rank)
		return target.memcpy(dst, src, width * element_size, dependencies...);

	const size_t row = axes[first];
	const size_t height = region.extent[row];
	const size_t dst_pitch = region.dst_stride[row];
	const size_t src_pitch = region.src_stride[row];

	if (dst_pitch >= width && src_pitch >= width)
	{
		if (first + 1 == rank)
			return target.memcpy_2d(dst, dst_pitch * element_size, src, src_pitch * element_size, width * element_size, height, dependencies...);

		// A subvolume keeps the full parent slice stride even if it covers fewer rows.
		if (first + 2 == rank)
		{
			const size_t plane = axes[first + 1];
			const size_t dst_slice = region.dst_stride[plane];
			const size_t src_slice = region.src_stride[plane];

			if (dst_slice % dst_pitch == 0 && src_slice % src_pitch == 0 && dst_slice / dst_pitch >= height && src_slice / src_pitch >= height)
			{
				return target.memcpy_3d(dst, dst_pitch * element_size, dst_slice / dst_pitch, src, src_pitch * element_size, src_slice / src_pitch, width * element_size, height, region.extent[plane], dependencies...);
			}
		}
	}

	return target.launch(NS_NAMESPACE::kernel::copy_strided_bytes, dependencies..., NS_NAMESPACE::ceil_div(count, 256), 256)(
		static_cast<NS_NAMESPACE::byte*>(dst), static_cast<const NS_NAMESPACE::byte*>(src), region, element_size);
}


NS_NAMESPACE::Stream & NS_NAMESPACE::Stream::copy_strided(void * dst, const void * src, const detail::CopyRegion & region, size_t element_size)
{
	return ::copy_strided(*this, dst, src, region, element_size);
}


NS_NAMESPACE::Graph::Dep NS_NAMESPACE::Graph::copy_strided(void * dst, const void * src, const detail::CopyRegion & region, size_t element_size, Span<const Dep> dependencies)
{
	return ::copy_strided(*this, dst, src, region, element_size, dependencies);
}
