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

#include "allocator.h"

namespace NS_NAMESPACE
{
	/*****************************************************************************
	*****************************    MemoryPool    *******************************
	*****************************************************************************/

	/**
	 *	@brief		An explicit CUDA memory pool on one device.
	 *	@details	Allocators keep both the pool and their stream alive. Linear allocations
	 *				and frees are enqueued on that stream. Order accesses on other streams
	 *				with events before use and before releasing the allocation.
	 *				CUDA arrays and mipmaps retain the regular DeviceAllocator behavior.
	 */
	class MemoryPool
	{
		NS_NONCOPYABLE(MemoryPool)

	public:

		//!	@brief		Create a memory pool on the specified device.
		NS_API explicit MemoryPool(Device * device);

		//!	@brief		Devices without CUDA memory pool support can use the default allocator.
		NS_API static bool is_supported(const Device * device) noexcept;

		//!	@brief		Create a stream-ordered allocator without changing the device's current pool.
		NS_API DevAllocPtr create_allocator(std::shared_ptr<Stream> stream) const;

		//!	@brief		Return the underlying CUDA memory pool handle.
		cudaMemPool_t handle() const { return pool_.get(); }

		//!	@brief		Return pointer to the device associated with.
		Device * device() const { return device_; }

	public:

		//!	@brief		Retention target in bytes at a stream, event or device synchronization.
		NS_API void set_release_threshold(uint64_t bytes);

		//!	@brief		Retention target in bytes at a stream, event or device synchronization.
		NS_API uint64_t release_threshold() const;

		//!	@brief		Bytes currently held by the pool, including unused storage.
		NS_API uint64_t reserved_bytes() const;

		//!	@brief		Bytes currently in use by allocations from this pool.
		NS_API uint64_t used_bytes() const;

		//!	@brief		Ask CUDA to return unused storage while keeping at least the specified number of bytes.
		NS_API void trim_to(size_t bytes = 0);

	private:

		Device * const							device_;

		std::shared_ptr<CUmemPoolHandle_st>		pool_;
	};
}
