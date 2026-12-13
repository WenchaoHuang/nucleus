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
#pragma once

#include "fwd.h"
#include "vector_types.h"
#include "vector_traits.h"

namespace NS_NAMESPACE
{
	/*****************************************************************************
	*******************************    Utility    ********************************
	*****************************************************************************/

	/**
	 *	@brief		Computes the ceiling of integer division (x/y)
	 *	@example	stream.launch(kernel, ns::ceil_div(count, 256), 256)(...);
	 *	@note		The divisor must be nonzero and the result must fit a CUDA grid dimension.
	 */
	constexpr uint32_t ceil_div(size_t x, size_t y) { return static_cast<uint32_t>(x / y + (x % y != 0)); }


	/**
	 *	@brief		Rounds up a value to the nearest multiple of the given alignment.
	 *	@example	size_t pitch = align_up(width, 16);
	 *	@note		Useful for memory alignment, thread/block sizing, or buffer strides.
	 *				Alignment must be a non-zero positive integer.
	 */
	constexpr size_t align_up(size_t x, size_t alignment)
	{
		const size_t remainder = x % alignment;

		return remainder ? x + (alignment - remainder) : x;
	}


	/**
	 *	@brief		Computes the end offset after appending an aligned array of elements.
	 *	@param[in]	offset -The current buffer offset.
	 *	@param[in]	count - The number of elements to append.
	 *	@return		The offset immediately after the appended elements.
	 *	@note		The starting offset is first aligned to the alignment requirement of Type,
	 *				then advanced by the size of count elements.
	 */
	template<typename Type> constexpr size_t aligned_end_offset(size_t offset, size_t count)
	{
		return count ? align_up(offset, alignof(Type)) + sizeof(Type) * count : offset;
	}


	/**
	 *	@brief		Converts cubemap face coordinates to a unnormalized 3D direction vector.
	 *	@tparam		Type - The vector type to return (must be compatible with float3).
	 *	@param[in]	face - Cubemap face index (0 to 5).
	 *	@param[in]	x - X coordinate on the cubemap face [0, size-1].
	 *	@param[in]	y - Y coordinate on the cubemap face [0, size-1].
	 *	@param[in]	size - Size of the cubemap face (width/height).
	 *	@note		Face indices correspond to: 0=+X, 1=-X, 2=+Y, 3=-Y, 4=+Z, 5=-Z.
	 */
	template<float3_like Type = float3> constexpr Type cubemap_texel_to_direction(int face, float x, float y, int size)
	{
		float u = 2.0f * x / float(size) - 1.0f;
		float v = 2.0f * y / float(size) - 1.0f;

		switch (face)
		{
			case 0:  return Type{  1.0f, -v, -u };	// +X
			case 1:  return Type{ -1.0f, -v,  u };	// -X
			case 2:  return Type{  u,  1.0f,  v };	// +Y
			case 3:  return Type{  u, -1.0f, -v };	// -Y
			case 4:  return Type{  u, -v,  1.0f };	// +Z
			default: return Type{ -u, -v, -1.0f };	// -Z
		}
	}

	/*****************************************************************************
	***************************    BinaryCompatible    ***************************
	*****************************************************************************/

	//!	Utility functions to reinterpret buffer slices as another compatible element type.
	template<typename DstType, typename SrcType> BufferSlice<DstType> slice_cast(BufferSlice<SrcType> view);
	template<typename DstType, typename SrcType> BufferSlice2D<DstType> slice_cast(BufferSlice2D<SrcType> view);
	template<typename DstType, typename SrcType> BufferSlice3D<DstType> slice_cast(BufferSlice3D<SrcType> view);

	template<typename DstType, typename SrcType> BufferSlice<const DstType> slice_cast(BufferSlice<const SrcType> view);
	template<typename DstType, typename SrcType> BufferSlice2D<const DstType> slice_cast(BufferSlice2D<const SrcType> view);
	template<typename DstType, typename SrcType> BufferSlice3D<const DstType> slice_cast(BufferSlice3D<const SrcType> view);

	//! Utility functions to reinterpret device pointers as another compatible element type.
	template<typename DstType, typename SrcType> NS_CUDA_CALLABLE dev::Ptr<const DstType> ptr_cast(dev::Ptr<const SrcType> ptr);
	template<typename DstType, typename SrcType> NS_CUDA_CALLABLE dev::Ptr2<const DstType> ptr_cast(dev::Ptr2<const SrcType> ptr);
	template<typename DstType, typename SrcType> NS_CUDA_CALLABLE dev::Ptr3<const DstType> ptr_cast(dev::Ptr3<const SrcType> ptr);

	template<typename DstType, typename SrcType> NS_CUDA_CALLABLE dev::Ptr<DstType> ptr_cast(dev::Ptr<SrcType> ptr);
	template<typename DstType, typename SrcType> NS_CUDA_CALLABLE dev::Ptr2<DstType> ptr_cast(dev::Ptr2<SrcType> ptr);
	template<typename DstType, typename SrcType> NS_CUDA_CALLABLE dev::Ptr3<DstType> ptr_cast(dev::Ptr3<SrcType> ptr);
}
