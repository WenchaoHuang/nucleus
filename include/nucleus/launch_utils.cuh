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

#include "graph.h"
#include "stream.h"
#include "device.h"
#include "logger.h"
#include "utility.h"
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <array>
#include <cstring>

#ifndef __CUDACC__
	// This is a no-op for actual compilation,
	// only for suppressing MSVC IntelliSense errors.
	#define __CUDACC__
	#error This file should be inclued in *.cu files only!
#endif

namespace NS_NAMESPACE
{
	/*****************************************************************************
	********************************    utils    *********************************
	*****************************************************************************/

	/**
	 *	@brief		Returns the globally unique thread ID in a 1D grid-block layout.
	 */
	__device__ __forceinline__ unsigned int tid() { return blockDim.x * blockIdx.x + threadIdx.x; }


	/**
	 *	@brief		Macro that automatically bounds-checks thread ID.
	 *	@details	1. Calculating the global thread ID (i)
	 *				2. Early-exiting if thread ID is out of bounds
	 * 
	 *	@note		- UPPER_CASE (NS_BOUNDS_CHECK): For codebases enforcing strict conventions
	 *				- lower_case (ns_bounds_check): For ergonomic coding and rapid prototyping
	 *				(Can you guess which one I prefer?)
	 */
	#define NS_BOUNDS_CHECK(i, num_threads)		const auto i = ns::tid();	if (i >= (num_threads)) return;
	#define ns_bounds_check(i, num_threads)		NS_BOUNDS_CHECK(i, num_threads)
	#define CUDA_for(i, num_threads)			NS_BOUNDS_CHECK(i, num_threads)

	/*****************************************************************************
	********************************    Device    ********************************
	*****************************************************************************/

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
	template<typename Type> Type * Device::get_symbol_address(const Type * symbol) const
	{
		this->set_current();

		void * address = nullptr;

		// The C++ overload would take the address of the local pointer.
		cudaError_t err = cudaGetSymbolAddress(&address, static_cast<const void*>(symbol));

		if (err != cudaSuccess)
		{
			throw static_cast<ErrorCode>(err);
		}

		return static_cast<Type*>(address);
	}


	/**
	 *	@brief		Returns occupancy for a device function.
	 *	@param[in]	func - Kernel function for which occupancy is calculated
	 *	@param[in]	block_size - Block size the kernel is intended to be launched with
	 *	@param[in]	dynamic_s_mem_size - Per-block dynamic shared memory usage intended, in bytes.
	 *	@throw		ErrorCode - If the CUDA occupancy query fails.
	 */
	inline int Device::occupancy_max_active_blocks_per_multiprocessor(const void * func, int block_size, size_t dynamics_mem_size)
	{
		int num_blocks = 0;

		this->set_current();

		cudaError_t err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&num_blocks, func, block_size, dynamics_mem_size);

		if (err != cudaSuccess)
		{
			throw static_cast<ErrorCode>(err);
		}

		return num_blocks;
	}

	/*****************************************************************************
	********************************    kernel    ********************************
	*****************************************************************************/

	namespace kernel
	{
		// Keep header-defined kernel entries local to each CUDA translation unit.
		template<typename Type> static __global__ void memset(Type * values, Type value, size_t count)
		{
			const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

			if (i < count)
				values[i] = value;
		}


		//!	@brief		Expands a logical element number without including any padding.
		template<typename Shape> __device__ void coordinates(const Shape & shape, size_t i, size_t * indices)
		{
			for (size_t dim = Shape::rank() - 1; dim > 0; --dim)
			{
				indices[dim] = i % shape.extent(dim);

				i /= shape.extent(dim);
			}

			indices[0] = i;
		}


		//!	@brief		Uses the same logical coordinates in both views, including a larger destination.
		template<typename Dst, typename Src> static __global__ void copy(Dst dst, Src src)
		{
			const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

			if (i >= src.size())
				return;

			if constexpr (Src::rank() == 0)
			{
				dst() = static_cast<typename Dst::value_type>(src());
			}
			else
			{
				size_t indices[Src::rank()];

				coordinates(src.extents(), i, indices);

				dst[indices] = static_cast<typename Dst::value_type>(src[indices]);
			}
		}


		//!	@brief		Assigns through the view's mapping and accessor.
		template<typename View> static __global__ void fill(View values, typename View::value_type value)
		{
			const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

			if (i >= values.size())
				return;

			if constexpr (View::rank() == 0)
			{
				values() = value;
			}
			else
			{
				size_t indices[View::rank()];

				coordinates(values.extents(), i, indices);

				values[indices] = value;
			}
		}
	}

	/*****************************************************************************
	********************************    Stream    ********************************
	*****************************************************************************/

	/**
	 *	@brief		Copies data to the given symbol on the device.
	 *	@param[in]	symbol - Device symbol address.
	 *	@param[in]	offset - Offset from start of symbol in bytes.
	 *	@param[in]	src - Source memory address.
	 *	@param[in]	count - Element count to copy in bytes.
	 *	@retval		Stream - Reference to this stream (enables method chaining).
	 *	@throw		ErrorCode - If the CUDA operation fails.
	 */
	inline Stream & Stream::memcpy_to_symbol_impl(const void * symbol, size_t offset, const void * src, size_t count)
	{
		this->acquire_device_context();

		cudaError_t err = cudaMemcpyToSymbolAsync(symbol, src, count, offset, cudaMemcpyDefault, stream_);

		if (err != cudaSuccess)
		{
			throw static_cast<ErrorCode>(err);
		}
		else if (force_sync_)
		{
			this->sync();
		}

		return *this;
	}


	/**
	 *	@brief		Copies data from the given symbol on the device
	 *	@param[in]	src - Destination memory address.
	 *	@param[in]	symbol - Device symbol address.
	 *	@param[in]	offset - Offset from start of symbol in bytes.
	 *	@param[in]	count - Element count to copy in bytes.
	 *	@retval		Stream - Reference to this stream (enables method chaining).
	 *	@throw		ErrorCode - If the CUDA operation fails.
	 */
	inline Stream & Stream::memcpy_from_symbol_impl(void * dst, const void * symbol, size_t offset, size_t count)
	{
		this->acquire_device_context();

		cudaError_t err = cudaMemcpyFromSymbolAsync(dst, symbol, count, offset, cudaMemcpyDefault, stream_);

		if (err != cudaSuccess)
		{
			throw static_cast<ErrorCode>(err);
		}
		else if (force_sync_)
		{
			this->sync();
		}

		return *this;
	}


	/**
	 *	@brief		Launches a device function
	 *	@param[in]	func - Device function symbol.
	 *	@param[in]	grid_dim - Grid dimensions.
	 *	@param[in]	block_dim - Block dimensions.
	 *	@param[in]	shared_mem_bytes - Number of bytes for shared memory.
	 *	@param[in]	args - Pointers to kernel arguments.
	 *	@retval		Stream - Reference to this stream (enables method chaining).
	 *	@throw		ErrorCode - If the CUDA operation fails.
	 *	@warning	Only available in *.cu files.
	 */
	inline Stream & Stream::launch_kernel_impl(const void * func, const dim3 & grid_dim, const dim3 & block_dim, size_t shared_mem, void ** args)
	{
		if (grid_dim.x && grid_dim.y && grid_dim.z && block_dim.x && block_dim.y && block_dim.z)
		{
			this->acquire_device_context();

			cudaError_t err = cudaLaunchKernel(func, grid_dim, block_dim, args, shared_mem, stream_);

			if (err != cudaSuccess)
			{
				throw static_cast<ErrorCode>(err);
			}
			else if (force_sync_)
			{
				this->sync();
			}
		}

		return *this;
	}


	/**
	 *	@brief		Prepares to launch a CUDA kernel with specified parameters and dependencies.
	 *	@param[in]	func - Device function symbol.
	 *	@param[in]	grid_dim - Grid dimensions.
	 *	@param[in]	block_dim - Block dimensions.
	 *	@param[in]	shared_mem - Number of bytes for shared memory.
	 *	@example	stream.launch(KernelAdd, grid_dim, block_dim, shared_mem)(A, B, C, count);
	 *	@note		The returned lambda is a temporary object that should be used immediately to configure and launch the kernel.
	 *				It encapsulates all necessary information for the kernel launch, including the kernel function, its arguments.
	 *	@throw		ErrorCode - When invoking the returned callable, if the CUDA launch or synchronization fails.
	 *	@warning	Only available in *.cu files (implemented in launch_utils.cuh).
	 */
	template<typename... Args> auto Stream::launch(KernelFunc<Args...> func, const dim3 & grid_dim, const dim3 & block_dim, size_t shared_mem)
	{
		return [=, this](Args... args) -> Stream& { void * params[] = { &args... }; return this->launch_kernel_impl(reinterpret_cast<const void*>(func), grid_dim, block_dim, shared_mem, params); };
	}

	//	Specialization for parameterless kernels
	template<> inline auto Stream::launch(KernelFunc<> func, const dim3 & grid_dim, const dim3 & block_dim, size_t shared_mem)
	{
		return [=, this]() -> Stream& { return this->launch_kernel_impl(reinterpret_cast<const void*>(func), grid_dim, block_dim, shared_mem, nullptr); };
	}


	namespace detail
	{
		//!	@brief		Own the launcher's predecessors, keeping short dependency lists inline.
		class LaunchDependencies
		{
		public:

			explicit LaunchDependencies(Span<const Graph::Dep> dependencies) : size_(dependencies.size())
			{
				if (size_ > local_.size())
					storage_.assign(dependencies.begin(), dependencies.end());
				else
					for (size_t i = 0; i < size_; ++i)
						local_[i] = dependencies[i];
			}

			Span<const Graph::Dep> span() const noexcept
			{
				return { size_ > local_.size() ? storage_.data() : local_.data(), size_ };
			}

		private:

			std::array<Graph::Dep, 2>	local_;
			std::vector<Graph::Dep>		storage_;
			size_t						size_;
		};


		//!	@brief		Use the same conversion kernel for stream launches and graph nodes.
		template<typename Target, typename Dst, typename Src, typename... Dependencies>
		decltype(auto) copy_kernel(Target & target, Dst dst, Src src, Dependencies... dependencies)
		{
			return target.launch(kernel::copy<Dst, Src>, dependencies..., ns::ceil_div(src.size(), 256), 256)(dst, src);
		}


		//!	@brief		Packed views with a default accessor can be filled as a single linear range.
		template<typename Target, typename View, typename... Dependencies>
		decltype(auto) fill_view(Target & target, View values, typename View::value_type value, int block_size, Dependencies... dependencies)
		{
			if constexpr (std::is_same_v<typename View::accessor_type, dev::DefaultAccessor<typename View::element_type>>)
			{
				if (values.is_unique() && values.is_exhaustive())
					return target.template fill<typename View::element_type>(values.data_handle(), value, values.size(), dependencies..., block_size);
			}

			return target.launch(kernel::fill<View>, dependencies..., ns::ceil_div(values.size(), block_size), block_size)(values, value);
		}
	}


	template<typename Type, typename Shape, typename Layout, typename Accessor>
	Stream & Stream::fill(dev::MDSpan<Type, Shape, Layout, Accessor> values, std::type_identity_t<Type> value, int block_size) requires(!std::is_const_v<Type>)
	{
		return detail::fill_view(*this, values, value, block_size);
	}


	/**
	 *	@brief		Initialize or set device memory to a value.
	 *	@param[in]	values - Pointer to the device memory.
	 *	@param[in]	value - Value to set for.
	 *	@param[in]	count - Count of values to set.
	 *	@param[in]	block_size - CUDA thread block size (default = 256, which is near-optimal for most modern GPUs).
	 *	@retval		Stream - Reference to this stream (enables method chaining).
	 *	@warning	Only available in *.cu files (CUDA compilation required).
	 */
	template<typename Type> Stream & Stream::fill(Type * values, Type value, size_t count, int block_size)
	{
		return this->launch(kernel::memset<Type>, ns::ceil_div(count, block_size), block_size)(values, value, count);
	}

	/*****************************************************************************
	********************************    Graph    *********************************
	*****************************************************************************/

	template<typename Type> Graph::Dep Graph::fill(Type * values, Type value, size_t count, Span<const Dep> dependencies, int block_size)
	{
		return this->launch(kernel::memset<Type>, dependencies, ns::ceil_div(count, block_size), block_size)(values, value, count);
	}


	template<typename Type, typename Shape, typename Layout, typename Accessor>
	Graph::Dep Graph::fill(dev::MDSpan<Type, Shape, Layout, Accessor> values, std::type_identity_t<Type> value, Span<const Dep> dependencies, int block_size) requires(!std::is_const_v<Type>)
	{
		return detail::fill_view(*this, values, value, block_size, dependencies);
	}


	template<typename... Args> Graph::Dep Graph::launch_kernel(KernelFunc<Args...> func, Span<const Dep> dependencies, const dim3 & grid_dim, const dim3 & block_dim, unsigned int shared_mem, Args... args)
	{
		if (immediate_launch_stream_ != nullptr)
		{
			immediate_launch_stream_->launch(func, grid_dim, block_dim, shared_mem)(args...);

			return {};
		}

		if (!grid_dim.x || !grid_dim.y || !grid_dim.z || !block_dim.x || !block_dim.y || !block_dim.z)
			return this->barrier(dependencies);

		constexpr size_t param_bytes = sizeof(grid_dim) + sizeof(block_dim) + sizeof(shared_mem) + (0 + ... + sizeof(args));
		char param_cache[param_bytes];
		size_t offset = 0;
		auto cache = [&](const auto & value)
		{
			std::memcpy(param_cache + offset, &value, sizeof(value));
			offset += sizeof(value);
		};

		cache(grid_dim);
		cache(block_dim);
		cache(shared_mem);
		(cache(args), ...);

		return this->record_node(reinterpret_cast<const void*>(func), dependencies, param_cache, param_bytes,
			[=](cudaGraph_t graph, cudaGraphNode_t & node, const cudaGraphNode_t * deps, size_t count) mutable
			{
				void * params[] = { &args..., nullptr };
				cudaKernelNodeParams launch_params = {};
				launch_params.func = reinterpret_cast<void*>(func);
				launch_params.kernelParams = sizeof...(args) ? params : nullptr;
				launch_params.sharedMemBytes = shared_mem;
				launch_params.blockDim = block_dim;
				launch_params.gridDim = grid_dim;

				cudaError_t err = node == nullptr ? cudaGraphAddKernelNode(&node, graph, deps, count, &launch_params)
												 : cudaGraphKernelNodeSetParams(node, &launch_params);

				if (err != cudaSuccess)
					throw static_cast<ErrorCode>(err);
			});
	}


	template<typename... Args> NS_NODISCARD auto Graph::launch(KernelFunc<Args...> func, Span<const Dep> dependencies, const dim3 & grid_dim, const dim3 & block_dim, unsigned int shared_mem)
	{
		return [=, recording = std::weak_ptr<Recording>(recording_), id = recording_->id, deps = detail::LaunchDependencies(dependencies)](Args... args) -> Dep
		{
			if (auto current = recording.lock(); current && current->id == id)
				return current->graph.launch_kernel(func, deps.span(), grid_dim, block_dim, shared_mem, args...);

			return {};
		};
	}

	template<typename... Args> NS_NODISCARD auto Graph::launch(KernelFunc<Args...> func, const dim3 & grid_dim, const dim3 & block_dim, unsigned int shared_mem)
	{
		return this->launch(func, {}, grid_dim, block_dim, shared_mem);
	}
}
