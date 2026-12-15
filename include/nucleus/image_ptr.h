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
#include <type_traits>

namespace NS_NAMESPACE
{
	/*****************************************************************************
	*******************************    ImagePtr    *******************************
	*****************************************************************************/

	/**
	 *	@brief		A non-owning pointer to a position in a CUDA array.
	 *	@tparam		Type - Texel type. Use const for read-only access and void for an untyped image.
	 *	@note		Keep the image alive until all stream operations using the image pointer have completed.
	 */
	template<typename Type> struct ImagePtr
	{
		using element_type = Type;
		using value_type = std::remove_cv_t<Type>;

		//!	@brief		Native CUDA array handle.
		cudaArray_t handle = nullptr;

		//!	@brief		Position in texels relative to the image origin.
		ulonglong3 pos = { 0, 0, 0 };

	public:

		//!	@brief		Adds qualifiers or erases the texel type without dropping qualifiers or changing the position.
		template<typename Other> constexpr operator ImagePtr<Other>() const noexcept
			requires((std::is_void_v<Other> || std::is_same_v<value_type, std::remove_cv_t<Other>>) && std::is_convertible_v<Type *, Other *>)
		{
			return ImagePtr<Other>{ handle, pos };
		}

		//!	@brief		Returns the native handle without the position.
		explicit constexpr operator cudaArray_t() const noexcept { return handle; }

		//!	@brief		Returns whether the image pointer refers to a CUDA array.
		explicit constexpr operator bool() const noexcept { return handle != nullptr; }

		//!	@brief		Tests for a null handle regardless of the position.
		constexpr bool operator==(std::nullptr_t) const noexcept { return handle == nullptr; }

	public:

		//!	@brief		Returns an image pointer displaced from the current position by the given texel offsets.
		constexpr ImagePtr offset(ulonglong x, ulonglong y = 0, ulonglong z = 0) const noexcept
		{
			return ImagePtr{ handle, { pos.x + x, pos.y + y, pos.z + z } };
		}

		//!	@brief		Returns an image pointer offset along the x axis.
		constexpr ImagePtr operator+(ulonglong delta) const noexcept { return offset(delta); }

		//!	@brief		Returns an image pointer offset in the current plane.
		constexpr ImagePtr operator+(ulonglong2 delta) const noexcept { return offset(delta.x, delta.y); }

		//!	@brief		Returns an image pointer offset along all three axes.
		constexpr ImagePtr operator+(ulonglong3 delta) const noexcept { return offset(delta.x, delta.y, delta.z); }

		//!	@brief		Advances the position along the x axis.
		constexpr ImagePtr & operator+=(ulonglong delta) noexcept { return *this = *this + delta; }

		//!	@brief		Advances the position in the current plane.
		constexpr ImagePtr & operator+=(ulonglong2 delta) noexcept { return *this = *this + delta; }

		//!	@brief		Advances the position along all three axes.
		constexpr ImagePtr & operator+=(ulonglong3 delta) noexcept { return *this = *this + delta; }
	};
}
