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

#include "memory_pool.h"
#include "device.h"
#include "logger.h"
#include "stream.h"
#include <cuda_runtime_api.h>

NS_USING_NAMESPACE

/*********************************************************************************
******************************    PoolAllocator    *******************************
*********************************************************************************/

namespace
{
	class PoolAllocator final : public DeviceAllocator
	{

	public:

		PoolAllocator(std::shared_ptr<Stream> stream, std::shared_ptr<CUmemPoolHandle_st> pool) :
			DeviceAllocator(stream->device()), stream_(std::move(stream)), pool_(std::move(pool)) {}

		Stream * allocation_stream() const noexcept override { return stream_.get(); }

	private:

		void * do_allocate_memory(size_t bytes) override
		{
			this->device()->set_current();

			void * ptr = nullptr;

			cudaError_t err = cudaMallocFromPoolAsync(&ptr, bytes, pool_.get(), stream_->handle());

			if (err != cudaSuccess)
				throw static_cast<ErrorCode>(err);

			return ptr;
		}

		void do_deallocate_memory(void * ptr) override
		{
			cudaError_t err = cudaFreeAsync(ptr, stream_->handle());

			if (err != cudaSuccess)
				NS_ERROR_LOG("%s.", cudaGetErrorString(err));
		}

		std::shared_ptr<Stream>					stream_;
		std::shared_ptr<CUmemPoolHandle_st>		pool_;
	};


	void destroy_pool(cudaMemPool_t pool) noexcept
	{
		cudaError_t err = cudaMemPoolDestroy(pool);

		if (err != cudaSuccess)
			NS_ERROR_LOG("%s.", cudaGetErrorString(err));
	}


	uint64_t get_attribute(cudaMemPool_t pool, cudaMemPoolAttr attribute)
	{
		uint64_t value = 0;

		cudaError_t err = cudaMemPoolGetAttribute(pool, attribute, &value);

		if (err != cudaSuccess)
			throw static_cast<ErrorCode>(err);

		return value;
	}
}

/*********************************************************************************
********************************    MemoryPool    ********************************
*********************************************************************************/

MemoryPool::MemoryPool(Device * device) : device_(device)
{
	device->set_current();

	cudaMemPoolProps props = {};
	props.handleTypes = cudaMemHandleTypeNone;
	props.allocType = cudaMemAllocationTypePinned;
	props.location.type = cudaMemLocationTypeDevice;
	props.location.id = device->id();

	cudaMemPool_t pool = nullptr;
	cudaError_t err = cudaMemPoolCreate(&pool, &props);

	if (err != cudaSuccess)
		throw static_cast<ErrorCode>(err);

	pool_.reset(pool, destroy_pool);
}


bool MemoryPool::is_supported(const Device * device) noexcept
{
	return device->properties()->memoryPoolsSupported != 0;
}


DevAllocPtr MemoryPool::create_allocator(std::shared_ptr<Stream> stream) const
{
	return std::make_shared<PoolAllocator>(std::move(stream), pool_);
}


void MemoryPool::set_release_threshold(uint64_t bytes)
{
	cudaError_t err = cudaMemPoolSetAttribute(pool_.get(), cudaMemPoolAttrReleaseThreshold, &bytes);

	if (err != cudaSuccess)
		throw static_cast<ErrorCode>(err);
}


uint64_t MemoryPool::release_threshold() const
{
	return get_attribute(pool_.get(), cudaMemPoolAttrReleaseThreshold);
}


uint64_t MemoryPool::reserved_bytes() const
{
	return get_attribute(pool_.get(), cudaMemPoolAttrReservedMemCurrent);
}


uint64_t MemoryPool::used_bytes() const
{
	return get_attribute(pool_.get(), cudaMemPoolAttrUsedMemCurrent);
}


void MemoryPool::trim_to(size_t bytes)
{
	cudaError_t err = cudaMemPoolTrimTo(pool_.get(), bytes);

	if (err != cudaSuccess)
		throw static_cast<ErrorCode>(err);
}
