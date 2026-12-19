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

#include "device_mdspan.h"

namespace NS_NAMESPACE::detail
{
	//!	@brief		Identifies element copies that preserve the object representation.
	template<typename Dst, typename Src> inline constexpr bool can_memcpy =
		std::is_same_v<Dst, std::remove_const_t<Src>> && std::is_trivially_copyable_v<Dst> && !std::is_volatile_v<Dst>;

	//!	@brief		Only a default accessor allows a transfer to bypass element access.
	template<typename View> inline constexpr bool has_strided_storage = View::is_always_strided() &&
		std::is_same_v<typename View::accessor_type, dev::DefaultAccessor<typename View::element_type>>;

	template<typename Dst, typename Src> inline constexpr bool can_copy_strided = Src::rank() <= 3 && has_strided_storage<Dst> && has_strided_storage<Src> &&
		can_memcpy<typename Dst::element_type, typename Src::element_type>;

	//!	@brief		Logical sizes and element strides in x, y, z order for both stream and graph copies.
	struct CopyRegion
	{
		template<typename Dst, typename Src> CopyRegion(const Dst & dst, const Src & src) noexcept
		{
			if constexpr (Src::rank() > 0)
			{
				for (size_t i = 0; i < Src::rank(); ++i)
				{
					const size_t dim = Src::rank() - 1 - i;

					extent[i] = src.extent(dim);
					dst_stride[i] = dst.stride(dim);
					src_stride[i] = src.stride(dim);
				}
			}
		}

		size_t	extent[3] = { 1, 1, 1 };
		size_t	dst_stride[3] = { 1, 1, 1 };
		size_t	src_stride[3] = { 1, 1, 1 };
	};

	//!	@brief		Instantiates element-wise conversion and custom accessors in launch_utils.cuh.
	template<typename Target, typename Dst, typename Src, typename... Dependencies>
	decltype(auto) copy_kernel(Target & target, Dst dst, Src src, Dependencies... dependencies);


	//!	@brief		Copies typed pointers, forwarding the dependency list only for graph nodes.
	template<typename Target, typename Dst, typename Src, typename... Dependencies>
	decltype(auto) copy_elements(Target & target, Dst * dst, const Src * src, size_t count, Dependencies... dependencies)
	{
		if constexpr (can_memcpy<Dst, Src>)
			return target.memcpy(static_cast<void*>(dst), src, count * sizeof(Dst), dependencies...);
		else
			return copy_kernel(target, dev::MDSpan(dst, count), dev::MDSpan(src, count), dependencies...);
	}
}
