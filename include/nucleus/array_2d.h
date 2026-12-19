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
	*******************************    Array2D    ********************************
	*****************************************************************************/

	/**
	 *	@brief		Owns a packed 2D array in row-major order.
	 *	@tparam		Type - Element type.
	 *	@note		Each dimension must fit in `uint32_t`. Device views borrow the
	 *				allocation and retain the shape they had when created.
	 */
	template<typename Type> class Array2D
	{
		NS_NONCOPYABLE(Array2D)

	public:

		using size_type = size_t;
		using element_type = Type;
		using extents_type = dev::DExtents<uint32_t, 2>;

	public:

		//!	@brief		Constructs an empty array.
		Array2D() noexcept = default;

		//!	@brief		Allocates a 2D array with specified dimensions using the default allocator.
		explicit Array2D(size_t width, size_t height) : Array2D(Runtime::default_allocator(), width, height) {}

		//!	@brief		Constructs and allocates a 2D array with specified dimensions.
		explicit Array2D(std::shared_ptr<Allocator> allocator, size_t width, size_t height) { this->resize(std::move(allocator), width, height); }

		//!	@brief		Transfers the allocation and shape, leaving the source empty.
		Array2D(Array2D && rhs) noexcept : array_(std::move(rhs.array_)), extents_(std::exchange(rhs.extents_, {})) {}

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

			array_.reallocate(std::move(allocator), width * height);

			extents_ = extents_type(height, width);
		}


		/**
		 *	@brief		Resizes the array using the default allocator.
		 *	@param[in]	width - New column count.
		 *	@param[in]	height - New row count.
		 *	@note		If the size changes, existing data will be lost.
		 */
		void resize(size_t width, size_t height)
		{
			auto allocator = Runtime::default_allocator();

			NS_ASSERT_LOG_IF(!allocator, "No default allocator!");

			this->resize(std::move(allocator), width, height);
		}


		/**
		 *	@brief		Changes array dimensions without reallocation.
		 *	@param[in]	width - New column count.
		 *	@param[in]	height - New row count.
		 */
		void reshape(size_t width, size_t height)
		{
			NS_ASSERT_LOG_IF(this->size() != width * height, "Size mismatch!");

			if (this->size() == width * height)
			{
				extents_ = extents_type(height, width);
			}
		}


		/**
		 *	@brief		Transfers the allocation to a flat array and resets all dimensions.
		 */
		Array<Type> release_array() noexcept
		{
			extents_ = {};

			return std::move(array_);
		}


		/**
		 *	@brief		Transfers the allocation and shape, leaving the source empty.
		 */
		Array2D & operator=(Array2D && rhs) noexcept
		{
			if (this != &rhs)
			{
				array_ = std::move(rhs.array_);
				extents_ = std::exchange(rhs.extents_, {});
			}
			return *this;
		}


		/**
		 *	@brief		Swaps the allocations and shapes of two arrays.
		 */
		void swap(Array2D & rhs) noexcept
		{
			array_.swap(rhs.array_);

			std::swap(extents_, rhs.extents_);
		}


		/**
		 *	@brief		Clears the array and releases all allocated memory.
		 */
		void clear() noexcept
		{
			array_.release();

			extents_ = {};
		}

	public:	// Views.

		/**
		 *	@brief		Returns a read-only span over the current 2D allocation.
		 * 	@note		Any static extents must match the current shape.
		 */
		template<size_t Width = dynamic_extent, size_t Height = dynamic_extent>
		dev::Span2D<const Type, Width, Height> cspan() const noexcept { return dev::Span2D<const Type, Width, Height>(*this); }


		/**
		 *	@brief		Returns a writable span over the current 2D allocation.
		 * 	@note		Any static extents must match the current shape.
		 */
		template<size_t Width = dynamic_extent, size_t Height = dynamic_extent>
		dev::Span2D<Type, Width, Height> span() noexcept { return dev::Span2D<Type, Width, Height>(*this); }


		/**
		 *	@brief		Returns a read-only span when accessed through a const array.
		 */
		template<size_t Width = dynamic_extent, size_t Height = dynamic_extent>
		dev::Span2D<const Type, Width, Height> span() const noexcept { return this->cspan<Width, Height>(); }

		/**
		 *	@brief		Returns a read-only rectangle starting at `(x, y)` with the array's strides.
		 *	@param[in]	sizes - Dynamic sizes or all sizes in width, height order.
		 */
		template<size_t Width = dynamic_extent, size_t Height = dynamic_extent, typename... Sizes>
		auto csubspan(size_t x, size_t y, Sizes... sizes) const noexcept
		{
			return this->cspan().template subspan<Width, Height>(x, y, sizes...);
		}


		//!	@brief		Returns a read-only rectangle when accessed through a const array.
		template<size_t Width = dynamic_extent, size_t Height = dynamic_extent, typename... Sizes>
		auto subspan(size_t x, size_t y, Sizes... sizes) const noexcept
		{
			return this->csubspan<Width, Height>(x, y, sizes...);
		}


		/**
		 *	@brief		Returns a writable rectangle starting at `(x, y)` with the array's strides.
		 *	@param[in]	sizes - Dynamic sizes or all sizes in width, height order.
		 */
		template<size_t Width = dynamic_extent, size_t Height = dynamic_extent, typename... Sizes>
		auto subspan(size_t x, size_t y, Sizes... sizes) noexcept
		{
			return this->span().template subspan<Width, Height>(x, y, sizes...);
		}


		/**
		 *	@brief		Returns a read-only row-major view indexed by `(y, x)`.
		 *	@note		The view borrows the allocation and retains the current shape.
		 */
		dev::MDSpan<const Type, dev::DExtents<size_t, 2>> mdspan() const noexcept { return this->cspan(); }


		/**
		 *	@brief		Returns a writable row-major view indexed by `(y, x)`.
		 *	@note		The view borrows the allocation and retains the current shape.
		 */
		dev::MDSpan<Type, dev::DExtents<size_t, 2>> mdspan() noexcept { return this->span(); }

	public:	// Observers.

		//!	@brief		Checks if the array is empty.
		bool empty() const noexcept { return array_.empty(); }

		//!	@brief		Returns the number of elements.
		size_type size() const noexcept { return array_.size(); }

		//!	@brief		Returns the byte count used for packed transfers.
		size_type bytes() const noexcept { return this->size_bytes(); }

		//!	@brief		Returns the size of the allocation in bytes.
		size_type size_bytes() const noexcept { return array_.size_bytes(); }

		//!	@brief		Returns the row pitch in bytes.
		size_type pitch() const noexcept { return sizeof(Type) * this->width(); }

		//!	@brief		Returns the number of elements in each row.
		uint32_t width() const noexcept { return extents_.extent(1); }

		//!	@brief		Returns the number of rows.
		uint32_t height() const noexcept { return extents_.extent(0); }

		//!	@brief		Returns the shape in `(y, x)` order.
		const extents_type & extents() const noexcept { return extents_; }

		//!	@brief		Returns the size of dimension \p dim.
		size_type extent(size_t dim) const noexcept { return extents_.extent(dim); }

		//!	@brief		Returns the stride of dimension \p dim in elements.
		size_type stride(size_t dim) const noexcept { return this->cspan().stride(dim); }

		//!	@brief		Returns the allocator associated with the storage.
		const std::shared_ptr<Allocator> & allocator() const noexcept { return array_.allocator(); }

		//!	@brief		Returns a constant pointer to the underlying memory.
		const Type * data() const noexcept { return array_.data(); }

		//!	@brief		Returns a mutable pointer to the underlying memory.
		Type * data() noexcept { return array_.data(); }

	public:	// Element access.

		//!	@brief		Returns a writable view of row \p y.
		dev::Span<Type> operator[](size_t y) noexcept { return this->span()[y]; }

		//!	@brief		Returns a read-only view of row \p y.
		dev::Span<const Type> operator[](size_t y) const noexcept { return this->cspan()[y]; }

		//!	@brief		Returns a const reference to the element at `(y, x)`.
		const Type & operator()(size_t y, size_t x) const noexcept { return this->cspan()(y, x); }

		//!	@brief		Returns a mutable reference to the element at `(y, x)`.
		Type & operator()(size_t y, size_t x) noexcept { return this->span()(y, x); }

	private:

		Array<Type>			array_;
		extents_type		extents_;
	};
}
