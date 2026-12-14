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
#include "device_pointer.h"

namespace NS_NAMESPACE
{
	/*****************************************************************************
	*******************************    Array3D    ********************************
	*****************************************************************************/

	/**
	 *	@brief		A 3D array template that provides device-accessible memory management.
	 */
	template<typename Type> class Array3D : public dev::Ptr3<Type>
	{
		NS_NONCOPYABLE(Array3D)

	public:

		//!	@brief		Construct an empty array.
		Array3D() noexcept : dev::Ptr3<Type>(nullptr), array_() {}

		//!	@brief		Allocates a 3D array with specified dimensions using the default allocator.
		explicit Array3D(size_t width, size_t height, size_t depth) : Array3D(Runtime::default_allocator(), width, height, depth) {}

		//!	@brief		Constructs and allocates a 2D array with specified dimensions.
		explicit Array3D(std::shared_ptr<Allocator> allocator, size_t width, size_t height, size_t depth) : Array3D() { this->resize(std::move(allocator), width, height, depth); }

		//!	@brief		Move constructor. Transfers ownership from another array.
		Array3D(Array3D && rhs) :
			dev::Ptr3<Type>(std::exchange(rhs.data_, nullptr), std::exchange(rhs.width_, 0), std::exchange(rhs.height_, 0), std::exchange(rhs.depth_, 0)), array_(std::move(rhs.array_)) {}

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
			{
				array_ = Array<Type>(std::move(allocator), width * height * depth);

				dev::Ptr3<Type>::height_ = static_cast<uint32_t>(height);

				dev::Ptr3<Type>::width_ = static_cast<uint32_t>(width);

				dev::Ptr3<Type>::depth_ = static_cast<uint32_t>(depth);

				dev::Ptr3<Type>::data_ = array_.data();
			}
			else if ((this->width() != width) || (this->height() != height) || (this->depth() != depth))
			{
				dev::Ptr3<Type>::height_ = static_cast<uint32_t>(height);

				dev::Ptr3<Type>::width_ = static_cast<uint32_t>(width);

				dev::Ptr3<Type>::depth_ = static_cast<uint32_t>(depth);
			}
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
			{
				dev::Ptr3<Type>::height_ = static_cast<uint32_t>(height);

				dev::Ptr3<Type>::width_ = static_cast<uint32_t>(width);

				dev::Ptr3<Type>::depth_ = static_cast<uint32_t>(depth);
			}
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
			dev::Ptr3<Type>::width_ = 0;
			
			dev::Ptr3<Type>::depth_ = 0;

			dev::Ptr3<Type>::height_ = 0;

			dev::Ptr3<Type>::data_ = nullptr;

			return std::exchange(array_, Array<Type>());
		}


		/**
		 *	@brief		Move assignment operator.
		 */
		void operator=(Array3D && rhs) noexcept
		{
			if (this != &rhs)
			{
				dev::Ptr3<Type>::data_ = std::exchange(rhs.data_, nullptr);

				dev::Ptr3<Type>::height_ = std::exchange(rhs.height_, 0);

				dev::Ptr3<Type>::width_ = std::exchange(rhs.width_, 0);

				dev::Ptr3<Type>::depth_ = std::exchange(rhs.depth_, 0);

				array_ = std::move(rhs.array_);
			}
		}



		/**
		 *	@brief		Swaps the contents.
		 */
		void swap(Array3D & rhs) noexcept
		{
			std::swap(dev::Ptr3<Type>::height_, rhs.height_);

			std::swap(dev::Ptr3<Type>::width_, rhs.width_);

			std::swap(dev::Ptr3<Type>::depth_, rhs.depth_);

			std::swap(dev::Ptr3<Type>::data_, rhs.data_);

			array_.swap(rhs.array_);
		}


		/**
		 *	@brief		Clears the array and releases all allocated memory.
		 */
		void clear() noexcept
		{
			dev::Ptr3<Type>::data_ = nullptr;

			dev::Ptr3<Type>::height_ = 0;

			dev::Ptr3<Type>::depth_ = 0;

			dev::Ptr3<Type>::width_ = 0;

			array_ = Array<Type>();
		}


		/**
		 *	@brief		Return constant version of device pointer.
		 *	@note		Provides an explicit method to get device pointer.
		 */
		dev::Ptr3<const Type> ptr() const { return *this; }


		/**
		 *	@brief		Returns device pointer.
		 *	@note		Provides an explicit method to get device pointer.
		 */
		dev::Ptr3<Type> ptr() { return *this; }


		/**
		 *	@brief		Returns a read-only row-major view indexed by `(z, y, x)`.
		 *	@note		The view borrows the allocation and retains the current shape.
		 */
		dev::MDSpan<const Type, dev::DExtents<size_t, 3>> mdspan() const noexcept
		{
			return dev::MDSpan<const Type, dev::DExtents<size_t, 3>>(this->data(), this->depth(), this->height(), this->width());
		}


		/**
		 *	@brief		Returns a writable row-major view indexed by `(z, y, x)`.
		 *	@note		The view borrows the allocation and retains the current shape.
		 */
		dev::MDSpan<Type, dev::DExtents<size_t, 3>> mdspan() noexcept
		{
			return dev::MDSpan<Type, dev::DExtents<size_t, 3>>(this->data(), this->depth(), this->height(), this->width());
		}

	private:

		Array<Type>		array_;
	};
}
