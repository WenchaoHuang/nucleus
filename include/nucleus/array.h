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
#include "runtime.h"
#include "allocator.h"
#include "device_span.h"
#include <utility>

namespace NS_NAMESPACE
{
	/*****************************************************************************
	********************************    Array    *********************************
	*****************************************************************************/

	/**
	 *	@brief		Owns a contiguous allocation of typed memory.
	 *	@note		Elements are not initialized, constructed, or destroyed.
	 */
	template<typename Type> class Array
	{
		NS_NONCOPYABLE(Array)

	public:

		using pointer		  = Type *;
		using iterator		  = Type *;
		using reference		  = Type &;
		using size_type		  = size_t;
		using element_type	  = Type;
		using const_pointer	  = const Type *;
		using const_iterator  = const Type *;
		using const_reference = const Type &;
		using difference_type = std::ptrdiff_t;
		using value_type	  = std::remove_cv_t<Type>;

	public:

		/**
		 *	@brief		Constructs an empty array with no allocated memory.
		 */
		Array() noexcept = default;


		/**
		 *	@brief		Allocates array with \p count elements using the default allocator.
		 *	@param[in]	count - Number of elements to allocate.
		 *	@throws		ErrorCode - In case of allocation failure.
		 *	@note		Elements are not initialized, constructed, or destroyed.
		 */
		explicit Array(size_type count) : Array(Runtime::default_allocator(), count) {}


		/**
		 *	@brief		Allocates array with \p count elements using the specified allocator.
		 *	@param[in]	allocator - Allocator to use for memory allocation.
		 *	@param[in]	count - Number of elements to allocate, default is 0.
		 *	@throws		ErrorCode - In case of allocation failure.
		 *	@note		Elements are not initialized, constructed, or destroyed.
		 */
		explicit Array(std::shared_ptr<Allocator> allocator, size_type count = 0) { this->reallocate(allocator, count); }


		/**
		 *	@brief		Move constructor. Transfers ownership from another array.
		 */
		Array(Array && other) noexcept : allocator_(std::move(other.allocator_)), count_(std::exchange(other.count_, 0)), data_(std::exchange(other.data_, nullptr)) {}


		/**
		 *	@brief		Destructor. Releases allocated memory.
		 */
		~Array() noexcept { this->release(); }

	public:

		/**
		 *	@brief		Reallocates the array with a new allocator and count.
		 *	@note		If allocation fails, the original allocation is unchanged.
		 *	@param[in]	allocator - Allocator to use for memory allocation.
		 *	@param[in]	count - Number of elements to allocate.
		 *	@throws		ErrorCode - In case of allocation failure.
		 */
		void reallocate(std::shared_ptr<Allocator> allocator, size_type count)
		{
			if (allocator_ != allocator || count_ != count)
			{
				auto data = count ? static_cast<Type *>(allocator->allocate_memory(sizeof(Type) * count)) : nullptr;

				this->release();
				allocator_ = std::move(allocator);
				count_	   = count;
				data_	   = data;
			}
		}


		/**
		 *	@brief		Reallocates the array with a new count using default allocator.
		 *	@param[in]	count - Number of elements to allocate.
		 *	@throws		ErrorCode - In case of allocation failure.
		 */
		void reallocate(size_type count) { this->reallocate(Runtime::default_allocator(), count); }


		/**
		 *	@brief		Move assignment operator. Transfers ownership from another array.
		 */
		Array & operator=(Array && other) noexcept
		{
			if (this != &other)
			{
				this->release();
				allocator_ = std::move(other.allocator_);
				data_	   = std::exchange(other.data_, nullptr);
				count_	   = std::exchange(other.count_, 0);
			}
			return *this;
		}


		/**
		 *	@brief		Swaps the contents of this array with another array.
		 */
		void swap(Array & other) noexcept
		{
			std::swap(allocator_, other.allocator_);
			std::swap(count_, other.count_);
			std::swap(data_, other.data_);
		}


		/**
		 *	@brief		Releases the allocated memory and resets the array to an empty state.
		 */
		void release() noexcept
		{
			if (data_ != nullptr)
				allocator_->deallocate_memory(data_);

			allocator_.reset();
			data_  = nullptr;
			count_ = 0;
		}

	public:

		/**
		 *	@brief		Returns device pointer.
		 *	@tparam		_Extent - The number of elements to view (default is `dynamic_extent`).
		 *	@note		Provides an explicit method to get device pointer.
		 */
		template<size_t _Extent = dynamic_extent> dev::Span<Type, _Extent> span()
		{
			NS_ASSERT(_Extent == dynamic_extent || _Extent <= count_);

			return dev::Span<Type, _Extent>(data_, _Extent == dynamic_extent ? count_ : _Extent);
		}


		/**
		 *	@brief		Return constant version of device pointer.
		 *	@tparam		_Extent - The number of elements to view (default is `dynamic_extent`).
		 *	@note		Provides an explicit method to get device pointer.
		 */
		template<size_t _Extent = dynamic_extent> dev::Span<const Type, _Extent> cspan() const
		{
			NS_ASSERT(_Extent == dynamic_extent || _Extent <= count_);

			return dev::Span<const Type, _Extent>(data_, _Extent == dynamic_extent ? count_ : _Extent);
		}
		template<size_t _Extent = dynamic_extent> dev::Span<const Type, _Extent> span() const
		{
			return this->cspan<_Extent>();
		}


		/**
		 *	@brief		Returns a subspan starting at \p offset with \p count elements.
		 *	@tparam		_Extent - The number of elements to view (default is `dynamic_extent`).
		 *	@param[in]	offset - Start element index (relative to this span).
		 *	@param[in]	count - Number of elements in the subspan (`_Extent` for rest).
		 */
		template<size_t _Extent = dynamic_extent> dev::Span<Type, _Extent> subspan(size_type offset, size_type count = _Extent) noexcept
		{
			NS_ASSERT(offset <= count_ /* subspan() offset exceeds span size */);
			NS_ASSERT(_Extent == dynamic_extent || offset + _Extent <= count_);
			NS_ASSERT(_Extent == dynamic_extent || count == _Extent);

			if (count == dynamic_extent)
				count = count_ - offset;

			return dev::Span<Type, _Extent>(data_ + offset, _Extent == dynamic_extent ? count : _Extent);
		}


		/**
		 *	@brief		Returns a subspan starting at \p offset with \p count elements.
		 *	@param[in]	offset - Start element index (relative to this span).
		 *	@param[in]	count - Number of elements in the subspan (dynamic_extent for rest).
		 */
		template<size_t _Extent = dynamic_extent> dev::Span<const Type, _Extent> csubspan(size_type offset, size_type count = _Extent) const noexcept
		{
			NS_ASSERT(offset <= count_ /* subspan() offset exceeds span size */);
			NS_ASSERT(_Extent == dynamic_extent || offset + _Extent <= count_);
			NS_ASSERT(_Extent == dynamic_extent || count == _Extent);

			if (count == dynamic_extent)
				count = count_ - offset;

			return dev::Span<const Type, _Extent>(data_ + offset, _Extent == dynamic_extent ? count : _Extent);
		}
		template<size_t _Extent = dynamic_extent> dev::Span<const Type, _Extent> subspan(size_type offset, size_type count = _Extent) const noexcept
		{
			return this->csubspan<_Extent>(offset, count);
		}

	public: // Observers.

		//!	@brief		Returns the number of elements.
		size_type size() const noexcept { return count_; }

		//!	@brief		Checks if the array is empty.
		bool empty() const noexcept { return count_ == 0; }

		//!	@brief		Returns the size of the allocation in bytes.
		size_type size_bytes() const noexcept { return sizeof(Type) * count_; }

		//!	@brief		Gets the allocator associated with.
		const std::shared_ptr<Allocator> & allocator() const noexcept { return allocator_; }

		//!	@brief		Returns a constant pointer to the underlying memory.
		const_pointer data() const noexcept { return data_; }

		//!	@brief		Returns a mutable pointer to the underlying memory.
		pointer data() noexcept { return data_; }

	public: // Iterators.

		//!	@brief		Returns a const iterator to the beginning.
		iterator begin() noexcept { return data_; }

		//!	@brief		Returns a const iterator to the end.
		iterator end() noexcept { return data_ + count_; }

		//!	@brief		Returns a const iterator to the beginning.
		const_iterator begin() const noexcept { return data_; }

		//!	@brief		Returns a const iterator to the end.
		const_iterator end() const noexcept { return data_ + count_; }

		//!	@brief		Returns a const iterator to the end (explicit, from C++23).
		const_iterator cend() const noexcept { return data_ + count_; }

		//!	@brief		Returns a const iterator to the beginning (explicit, from C++23).
		const_iterator cbegin() const noexcept { return data_; }

	public: //!	Element access.

		//!	@brief		Returns a const reference to the element at the given index.
		const_reference operator[](size_type pos) const noexcept
		{
			NS_ASSERT(pos < count_ /* index out of range */);

			return data_[pos];
		}

		//!	@brief		Returns a const reference to the element at the given index.
		reference operator[](size_type pos) noexcept
		{
			NS_ASSERT(pos < count_ /* index out of range */);

			return data_[pos];
		}

		//!	@brief		Returns a const reference to the first element.
		const_reference front() const noexcept
		{
			NS_ASSERT(data_ != nullptr /* front() called on empty buffer */);

			return data_[0];
		}

		//!	@brief		Returns a const reference to the first element.
		reference front() noexcept
		{
			NS_ASSERT(data_ != nullptr /* front() called on empty buffer */);

			return data_[0];
		}

		//!	@brief		Returns a const reference to the last element.
		const_reference back() const noexcept
		{
			NS_ASSERT(data_ != nullptr /* back() called on empty buffer */);

			return data_[count_ - 1];
		}

		//!	@brief		Returns a const reference to the last element.
		reference back() noexcept
		{
			NS_ASSERT(data_ != nullptr /* back() called on empty buffer */);

			return data_[count_ - 1];
		}

	private:

		std::shared_ptr<Allocator> allocator_;
		size_type				   count_{};
		Type *					   data_{};
	};
}
