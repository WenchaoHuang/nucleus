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

namespace NS_NAMESPACE
{
	/*****************************************************************************
	********************************    Device    ********************************
	*****************************************************************************/

	/**
	 *	@brief		Wrapper for CUDA device object.
	 */
	class Device
	{
		friend class Runtime;

	private:

		//!	@brief		Create device object.
		NS_API Device(int, const cudaDeviceProp&);

		//!	@brief		Destroy device object.
		NS_API ~Device() noexcept;

	public:

		/**
		 *	@brief		Trigger initialization of the CUDA context.
		 *	@return		CUDA success code on success, or the CUDA error code on failure.
		 */
		NS_API ErrorCode init() noexcept;


		/**
		 *	@brief		Return CUDA device ID.
		 */
		int id() const { return id_; }


		/**
		 *	@brief		Wait for compute device to finish.
		 *	@note		Block until the device has completed all preceding requested tasks.
		 *	@throw		ErrorCode - If the CUDA operation fails.
		 */
		NS_API void sync() const;


		/**
		 *	@brief		Set device to be used for GPU executions.
		 *	@note		Set the current device for the calling host thread without synchronizing.
		 *				Respects device changes made through the CUDA Runtime API.
		 *	@throw		ErrorCode - If the CUDA operation fails.
		 */
		NS_API void set_current() const;


		/**
		 *	@brief		query the size of free device memory.
		 *	@return		The free amount of memory available for allocation by the device in bytes.
		 *	@throw		ErrorCode - If the CUDA operation fails.
		 */
		NS_API size_t free_memory_size() const;


		/**
		 *	@brief		Return reference of the default stream.
		 */
		Stream & default_stream() { return *default_stream_.get(); }


		/**
		 *	@brief		Return the device properties.
		 *	@note		Requires CUDA Toolkit.
		 */
		const cudaDeviceProp * properties() const { return dev_prop_.get(); }


		/**
		 *	@brief		Return shared pointer to the default allocator.
		 */
		std::shared_ptr<DeviceAllocator> default_allocator() { return default_alloc_; }


		/**
		 *	@brief		Returns the device address of a global or constant memory symbol on this GPU.
		 *	@param[in]	symbol - Array symbol or address of a scalar symbol.
		 *	@return		A non-owning device pointer for use in host code only.
		 *	@note		Makes this device current on the calling thread.
		 *	@note		Pass the pointer to host APIs such as `cudaMemcpyAsync` or `cudaPointerGetAttributes`.
		 *				Use it with `Stream::copy` only for matching trivially copyable element types.
		 *				`Stream::memcpy_to_symbol` and `Stream::memcpy_from_symbol` require the original symbol.
		 *	@throw		ErrorCode - If the CUDA operation fails.
		 *	@warning	Do not dereference the pointer on the host or use it in device code.
		 *	@warning	Only available in *.cu files (implemented in launch_utils.cuh).
		 */
		template<typename Type> Type * get_symbol_address(const Type * symbol) const;


		/**
		 *	@brief		Returns occupancy for a device function.
		 *	@param[in]	func - Kernel function for which occupancy is calculated
		 *	@param[in]	block_size - Block size the kernel is intended to be launched with
		 *	@param[in]	dynamic_s_mem_size - Per-block dynamic shared memory usage intended, in bytes.
		 *	@throw		ErrorCode - If the CUDA operation fails.
		 */
		int occupancy_max_active_blocks_per_multiprocessor(const void * func, int block_size, size_t dynamics_mem_size = 0);

	private:

		const int									id_;
		const std::unique_ptr<cudaDeviceProp>		dev_prop_;
		const std::shared_ptr<DeviceAllocator>		default_alloc_;
		const std::shared_ptr<Stream>				default_stream_;
	};
}
