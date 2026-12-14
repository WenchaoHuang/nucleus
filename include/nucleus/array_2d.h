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
	*******************************    Array2D    ********************************
	*****************************************************************************/

	/**
	 *	@brief		A 2D array template that provides device-accessible memory management.
	 */
	template<typename Type> class Array2D : public dev::Ptr2<Type>
	{
		NS_NONCOPYABLE(Array2D)

	public:

		//!	@brief		Construct an empty array.
		Array2D() noexcept : dev::Ptr2<Type>(nullptr), array_() {}

		//!	@brief		Allocates a 2D array with specified dimensions using the default allocator.
		explicit Array2D(size_t width, size_t height) : Array2D(Runtime::default_allocator(), width, height) {}

		//!	@brief		Constructs and allocates a 2D array with specified dimensions.
		explicit Array2D(std::shared_ptr<Allocator> alloctor, size_t width, size_t height) : Array2D() { this->resize(std::move(alloctor), width, height); }

		//!	@brief		Move constructor. Transfers ownership from another array.
		Array2D(Array2D && rhs) : dev::Ptr2<Type>(std::exchange(rhs.data_, nullptr), std::exchange(rhs.width_, 0), std::exchange(rhs.height_, 0)),  array_(std::move(rhs.array_)) {}

	public:

		/**
		 *	@brief		Resizes the array with new dimensions and allocator.
		 *	@param[in]	allocator - New memory allocator (must not be null).
		 *	@param[in]	width - New column count.
		 *	@param[in]	height - New row count.
		 *	@note		If the allocator or size changes, existing data will be lost.
		 */
		void resize(std::shared_ptr<Allocator> allocator, size_t width, size_t height)
		{
			NS_ASSERT_LOG_IF(allocator == nullptr, "Empty allocator!");

			if ((this->allocator() != allocator) || (this->size() != width * height))
			{
				array_ = Array<Type>(std::move(allocator), width * height);

				dev::Ptr2<Type>::height_ = static_cast<uint32_t>(height);

				dev::Ptr2<Type>::width_ = static_cast<uint32_t>(width);

				dev::Ptr2<Type>::data_ = array_.data();
			}
			else if ((this->width() != width) || (this->height() != height))
			{
				dev::Ptr2<Type>::height_ = static_cast<uint32_t>(height);

				dev::Ptr2<Type>::width_ = static_cast<uint32_t>(width);
			}
		}


		/**
		 *	@brief		Resizes the array maintaining default allocator.
		 *	@param[in]	width - New column count
		 *	@param[in]	height - New row count
		 *	@note		If the size changes, existing data will be lost.
		 */
		void resize(size_t width, size_t height)
		{
			auto allocator = Runtime::default_allocator();

			NS_ASSERT_LOG_IF(!allocator, "No default allocator!");

			this->resize(allocator, width, height);
		}


		/**
		 *	@brief		Changes array dimensions without reallocation.
		 *	@param[in]	width - New column count
		 *	@param[in]	height - New row count
		 */
		void reshape(size_t width, size_t height)
		{
			NS_ASSERT_LOG_IF(this->size() != width * height, "Size mismatch!");

			if (this->size() == width * height)
			{
				dev::Ptr2<Type>::height_ = static_cast<uint32_t>(height);

				dev::Ptr2<Type>::width_ = static_cast<uint32_t>(width);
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
		 *	@note		After this call, the Array2D will be in an empty state.
		 */
		Array<Type> release_array()
		{
			dev::Ptr2<Type>::width_ = 0;

			dev::Ptr2<Type>::height_ = 0;

			dev::Ptr2<Type>::data_ = nullptr;

			return std::exchange(array_, Array<Type>());
		}


		/**
		 *	@brief		Move assignment operator.
		 */
		void operator=(Array2D && rhs) noexcept
		{
			if (this != &rhs)
			{
				dev::Ptr2<Type>::data_ = std::exchange(rhs.data_, nullptr);

				dev::Ptr2<Type>::height_ = std::exchange(rhs.height_, 0);

				dev::Ptr2<Type>::width_ = std::exchange(rhs.width_, 0);

				array_ = std::move(rhs.array_);
			}
		}


		/**
		 *	@brief		Swaps the contents.
		 */
		void swap(Array2D & rhs) noexcept
		{
			std::swap(dev::Ptr2<Type>::height_, rhs.height_);

			std::swap(dev::Ptr2<Type>::width_, rhs.width_);

			std::swap(dev::Ptr2<Type>::data_, rhs.data_);

			array_.swap(rhs.array_);
		}


		/**
		 *	@brief		Clears the array and releases all allocated memory.
		 */
		void clear() noexcept
		{
			dev::Ptr2<Type>::data_ = nullptr;

			dev::Ptr2<Type>::height_ = 0;

			dev::Ptr2<Type>::width_ = 0;

			array_ = Array<Type>();
		}


		/**
		 *	@brief		Return constant version of device pointer.
		 *	@note		Provides an explicit method to get device pointer.
		 */
		dev::Ptr2<const Type> ptr() const { return *this; }


		/**
		 *	@brief		Returns device pointer.
		 *	@note		Provides an explicit method to get device pointer.
		 */
		dev::Ptr2<Type> ptr() { return *this; }


		/**
		 *	@brief		Returns a read-only row-major view indexed by `(y, x)`.
		 *	@note		The view borrows the allocation and retains the current shape.
		 */
		dev::MDSpan<const Type, dev::DExtents<size_t, 2>> mdspan() const noexcept
		{
			return dev::MDSpan<const Type, dev::DExtents<size_t, 2>>(this->data(), this->height(), this->width());
		}


		/**
		 *	@brief		Returns a writable row-major view indexed by `(y, x)`.
		 *	@note		The view borrows the allocation and retains the current shape.
		 */
		dev::MDSpan<Type, dev::DExtents<size_t, 2>> mdspan() noexcept
		{
			return dev::MDSpan<Type, dev::DExtents<size_t, 2>>(this->data(), this->height(), this->width());
		}

	private:

		Array<Type>		array_;
	};
}
