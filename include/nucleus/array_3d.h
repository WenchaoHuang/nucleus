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
#include "array.h"
#include "logger.h"
#include "runtime.h"
#include "device_mdspan.h"

namespace NS_NAMESPACE
{
	/*****************************************************************************
	*******************************    Array3D    ********************************
	*****************************************************************************/

	/**
	 *	@brief		A 3D array template that provides device-accessible memory management.
	 */
	template<typename Type> class Array3D : public dev::Span3D<Type>
	{
		NS_NONCOPYABLE(Array3D)

		using _Base = dev::Span3D<Type>;

	public:

		//!	@brief		Construct an empty array.
		Array3D() noexcept = default;

		//!	@brief		Allocates a 3D array with specified dimensions using the default allocator.
		explicit Array3D(size_t width, size_t height, size_t depth) : Array3D(Runtime::default_allocator(), width, height, depth) {}

		//!	@brief		Constructs and allocates a 2D array with specified dimensions.
		explicit Array3D(std::shared_ptr<Allocator> allocator, size_t width, size_t height, size_t depth) : Array3D() { this->resize(std::move(allocator), width, height, depth); }

		//!	@brief		Move constructor. Transfers ownership from another array.
		Array3D(Array3D && rhs) noexcept : _Base(std::exchange(static_cast<_Base &>(rhs), nullptr)), array_(std::move(rhs.array_)) {}

	public:

		/**
		 *	@brief		Resizes the array with new dimensions and allocator.
		 *	@param[in]	allocator - New memory allocator (must not be null).
		 *	@param[in]	width - New column count.
		 *	@param[in]	height - New row count.
		 *	@param[in]	depth - New layer count.
		 *	@note		If the allocator or size changes, existing data will be lost.
		 */
		void resize(std::shared_ptr<Allocator> allocator, size_t width, size_t height, size_t depth)
		{
			NS_ASSERT_LOG_IF(allocator == nullptr, "Empty allocator!");

			if ((this->allocator() != allocator) || (this->size() != width * height * depth))
				array_ = Array<Type>(std::move(allocator), width * height * depth);

			_Base::operator=(dev::MDSpan(array_.data(), depth, height, width));
		}


		/**
		 *	@brief		Resizes the array maintaining default allocator.
		 *	@param[in]	width - New column count.
		 *	@param[in]	height - New row count.
		 *	@param[in]	depth - New layer count.
		 */
		void resize(size_t width, size_t height, size_t depth)
		{
			auto allocator = Runtime::default_allocator();

			NS_ASSERT_LOG_IF(!allocator, "No default allocator!");
			
			this->resize(allocator, width, height, depth);
		}


		/**
		 *	@brief		Changes array dimensions without reallocation.
		 *	@param[in]	width - New column count
		 *	@param[in]	height - New row count
		 *	@param[in]	depth - New layer count.
		 */
		void reshape(size_t width, size_t height, size_t depth)
		{
			NS_ASSERT_LOG_IF(this->size() != width * height * depth, "Size mismatch!");

			if (this->size() == width * height * depth)
				_Base::operator=(dev::MDSpan(array_.data(), depth, height, width));
		}


		/**
		 *	@brief		Gets the allocator associated with.
		 */
		const std::shared_ptr<Allocator> & allocator() const
		{
			return array_.allocator();
		}


		/**
		 *	@brief		Releases the ownership of the internal array and returns it.
		 *	@note		After this call, the Array3D will be in an empty state.
		 */
		Array<Type> release_array()
		{
			_Base::operator=(nullptr);

			return std::exchange(array_, Array<Type>());
		}


		/**
		 *	@brief		Move assignment operator.
		 */
		void operator=(Array3D && rhs) noexcept
		{
			if (this != &rhs)
			{
				_Base::operator=(std::exchange(static_cast<_Base &>(rhs), nullptr));

				array_ = std::move(rhs.array_);
			}
		}



		/**
		 *	@brief		Swaps the contents.
		 */
		void swap(Array3D & rhs) noexcept
		{
			std::swap(static_cast<_Base &>(*this), static_cast<_Base &>(rhs));

			array_.swap(rhs.array_);
		}


		/**
		 *	@brief		Clears the array and releases all allocated memory.
		 */
		void clear() noexcept
		{
			_Base::operator=(nullptr);

			array_ = Array<Type>();
		}


		//!	@brief		Returns a writable span over the current 3D allocation.
		dev::Span3D<Type> span() noexcept { return *this; }

		//!	@brief		Returns a read-only span over the current 3D allocation.
		dev::Span3D<const Type> cspan() const noexcept { return *this; }

		//!	@brief		Returns a read-only span when accessed through a const array.
		dev::Span3D<const Type> span() const noexcept { return this->cspan(); }


		/**
		 *	@brief		Returns a read-only row-major view indexed by `(z, y, x)`.
		 *	@note		The view borrows the allocation and retains the current shape.
		 */
		dev::MDSpan<const Type, dev::DExtents<size_t, 3>> mdspan() const noexcept
		{
			return *this;
		}


		/**
		 *	@brief		Returns a writable row-major view indexed by `(z, y, x)`.
		 *	@note		The view borrows the allocation and retains the current shape.
		 */
		dev::MDSpan<Type, dev::DExtents<size_t, 3>> mdspan() noexcept
		{
			return *this;
		}

	private:

		Array<Type>		array_;
	};
}
