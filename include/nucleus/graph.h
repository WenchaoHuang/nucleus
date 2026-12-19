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
#include "span.h"
#include "copy.h"
#include <cstring>
#include <functional>
#include <vector>
#include <unordered_set>

namespace NS_NAMESPACE
{
	struct ExecDep { uint64_t ID = 0; int Index = -1; };

	/*****************************************************************************
	********************************    Graph    *********************************
	*****************************************************************************/

	/**
	 *	@brief		Manages graph-based execution of CUDA kernels, enabling optimized dependency handling and execution ordering.
	 *	@note		The Graph class is designed to facilitate the efficient execution of CUDA kernels by constructing
	 *				and managing a graph of execution nodes. It provides mechanisms for launching kernels, synchronizing
	 *				operations, and managing memory transfers within the CUDA graph framework.
	 *	@warning	Only for CUDA-based project.
	 */
	class Graph
	{
		NS_NONCOPYABLE(Graph)

	public:

		//!	@brief		Create graph object.
		NS_API Graph();

		//!	@brief		Destroy graph object.
		NS_API ~Graph();

	public:

		/**
		 *	@brief		Restarts the graph for a new sequence of operations, optionally switching to immediate launch mode.
		 *	@param[in]	immediate_launch_stream - Optional stream to associate with the graph upon restart. If provided (non-null),
		 *              the graph switches to immediate launch mode, where operations are executed immediately on the
		 *              specified stream. If null, the graph resumes recording for the next execute(). Providing a non-null stream will cause subsequent calls to execute
		 *              to skip their execution sequence, assuming immediate execution has already been handled.
		 *	@note		This method resets the graph to a clean state, making it ready for new operations. It is useful
		 *              for efficiently reusing the graph object with different streams or modes without needing to
		 *              reconstruct or reinitialize the graph. The transition to immediate launch mode provides instant
		 *              operation execution on the provided stream, beneficial in scenarios where minimal latency is critical.
		 */
		NS_API void restart(Stream * immediate_launch_stream = nullptr);


		/**
		 *	@brief		Updates the graph's configuration if necessary and executes it using the provided stream.
		 *	@param[in]	stream - The stream on which the graph operations will be executed. This stream manages
		 *              the execution context and ensures that the graph operations are performed in the correct sequence
		 *              and with proper synchronization.
		 *	@note		This method handles any changes in the graph's topology or parameter configurations before
		 *              executing. It ensures that all nodes and dependencies are properly aligned and optimized
		 *              for execution. If no changes are required, it directly proceeds to execute the graph. If the graph
		 *              is already in immediate launch mode due to a non-null stream provided in restart, this method will
		 *              skip its operations to avoid redundant execution.
		 *	@note		Ideal for scenarios where periodic updates to the graph's configuration are necessary before execution,
		 *              such as updating data inputs or operation parameters.
		 */
		NS_API void execute(Stream * stream);


		/**
		 *	@brief		Creates a synchronization barrier that waits on the completion of specified dependencies.
		 *	@param[in]	dependencies - An array of dependencies that must complete before proceeding.
		 *	@return		ExecDep representing the dependency handle for the launched kernel.
		 */
		NS_API ExecDep barrier(Span<const ExecDep> dependencies = {});

	public:	// Byte transfers.

		/**
		 *	@brief		Copies bytes between non-overlapping buffers.
		 *	@note		A zero-length operation preserves its dependencies as a barrier.
		 */
		NS_API ExecDep memcpy(void * dst, const void * src, size_t bytes, Span<const ExecDep> dependencies = {});
		template<typename Type> ExecDep memcpy(Type*, const Type*, size_t, Span<const ExecDep> = {}) = delete;


		//!	@brief		Copies a rectangle. Both pitches and the width are in bytes.
		ExecDep memcpy_2d(void * dst, size_t dst_pitch, const void * src, size_t src_pitch, size_t width, size_t height, Span<const ExecDep> dependencies = {})
		{
			return this->memcpy_3d(dst, dst_pitch, height, src, src_pitch, height, width, height, 1, dependencies);
		}
		template<typename Type> ExecDep memcpy_2d(Type*, size_t, const Type*, size_t, size_t, size_t, Span<const ExecDep> = {}) = delete;


		/**
		 *	@brief		Copies a box. Both pitches and the width are in bytes.
		 *	@note		The source and destination heights are the row counts of their full slices.
		 */
		NS_API ExecDep memcpy_3d(void * dst, size_t dst_pitch, size_t dst_height, const void * src, size_t src_pitch, size_t src_height, size_t width, size_t height, size_t depth, Span<const ExecDep> dependencies = {});
		template<typename Type> ExecDep memcpy_3d(Type*, size_t, size_t, const Type*, size_t, size_t, size_t, size_t, size_t, Span<const ExecDep> = {}) = delete;


		//!	@brief		Repeats the low byte of value across a device buffer. Use fill() to assign elements.
		NS_API ExecDep memset(void * address, int value, size_t bytes, Span<const ExecDep> dependencies = {});


		//!	@brief		Fills every byte of a packed device span.
		template<typename Type, size_t Extent> ExecDep memset(dev::Span<Type, Extent> values, int value, Span<const ExecDep> dependencies = {}) requires(!std::is_const_v<Type>)
		{
			return this->memset(values.data(), value, values.size_bytes(), dependencies);
		}

		template<typename Type, size_t Width, size_t Height> ExecDep memset(dev::Span2D<Type, Width, Height> values, int value, Span<const ExecDep> dependencies = {}) requires(!std::is_const_v<Type>)
		{
			return this->memset(values.data(), value, values.size_bytes(), dependencies);
		}

		template<typename Type, size_t Width, size_t Height, size_t Depth> ExecDep memset(dev::Span3D<Type, Width, Height, Depth> values, int value, Span<const ExecDep> dependencies = {}) requires(!std::is_const_v<Type>)
		{
			return this->memset(values.data(), value, values.size_bytes(), dependencies);
		}

	public:	// Element operations.

		/**
		 *	@brief		Copies count elements between non-overlapping buffers.
		 *	@note		Conversions require a CUDA translation unit and device-accessible pointers.
		 */
		template<typename Dst, typename Src> ExecDep copy(Dst * dst, const Src * src, size_t count, Span<const ExecDep> dependencies = {}) requires(!std::is_const_v<Dst> && !std::is_void_v<Dst> && !std::is_void_v<Src>)
		{
			return detail::copy_elements(*this, dst, src, count, dependencies);
		}


		//!	@brief		Copies the source elements to the beginning of a writable device span.
		template<typename Dst, size_t DstExtent, typename Src, size_t SrcExtent>
		ExecDep copy(dev::Span<Dst, DstExtent> dst, dev::Span<Src, SrcExtent> src, Span<const ExecDep> dependencies = {}) requires(!std::is_const_v<Dst>)
		{
			return this->copy(dst.data(), src.data(), src.size(), dependencies);
		}


		//!	@brief		Uploads a host span. Its allocation must remain valid across replays.
		template<typename Type, size_t Extent> ExecDep copy(dev::Span<Type, Extent> dst, Span<const Type> src, Span<const ExecDep> dependencies = {}) requires(!std::is_const_v<Type> && detail::can_memcpy<Type, Type>)
		{
			return this->copy(dst.data(), src.data(), src.size(), dependencies);
		}


		//!	@brief		Downloads a device span. Wait for completion before accessing the host buffer.
		template<typename Type, size_t Extent> ExecDep copy(Span<Type> dst, dev::Span<const Type, Extent> src, Span<const ExecDep> dependencies = {}) requires(detail::can_memcpy<Type, Type>)
		{
			return this->copy(dst.data(), src.data(), src.size(), dependencies);
		}


		/**
		 *	@brief		Copies the source region to the origin of an equally ranked device view.
		 *	@warning	The views may not overlap. Each destination dimension must cover the source.
		 */
		template<typename Dst, typename DstShape, typename DstLayout, typename DstAccessor,
			     typename Src, typename SrcShape, typename SrcLayout, typename SrcAccessor>
		ExecDep copy(dev::MDSpan<Dst, DstShape, DstLayout, DstAccessor> dst, dev::MDSpan<Src, SrcShape, SrcLayout, SrcAccessor> src, Span<const ExecDep> dependencies = {})
			requires(!std::is_const_v<Dst> && DstShape::rank() == SrcShape::rank())
		{
			if constexpr (detail::can_copy_strided<decltype(dst), decltype(src)>)
				return this->copy_strided(dst.data_handle(), src.data_handle(), detail::CopyRegion(dst, src), sizeof(Dst), dependencies);
			else
				return detail::copy_kernel(*this, dst, src, dependencies);
		}


		//!	@brief		Assigns a typed value to count device elements. Include launch_utils.cuh.
		template<typename Type> ExecDep fill(Type * values, Type value, size_t count, Span<const ExecDep> dependencies = {}, int block_size = 256);


		//!	@brief		Assigns a typed value to all elements of a writable device span.
		template<typename Type, size_t Extent> ExecDep fill(dev::Span<Type, Extent> values, std::type_identity_t<Type> value, Span<const ExecDep> dependencies = {}, int block_size = 256) requires(!std::is_const_v<Type>)
		{
			return this->fill<Type>(values.data(), value, values.size(), dependencies, block_size);
		}


		//!	@brief		Fills the logical elements of a writable device view, preserving any padding.
		template<typename Type, typename Shape, typename Layout, typename Accessor>
		ExecDep fill(dev::MDSpan<Type, Shape, Layout, Accessor> values, std::type_identity_t<Type> value, Span<const ExecDep> dependencies = {}, int block_size = 256) requires(!std::is_const_v<Type>);

	public:

		/**
		 *	@brief		Prepares to launch a CUDA kernel with specified parameters and dependencies.
		 *	@param[in]	func - Device function symbol.
		 *	@param[in]	dependencies - Dependencies that must be resolved before this operation can start.
		 *	@param[in]	gDim - Grid dimensions.
		 *	@param[in]	bDim - Block dimensions.
		 *	@param[in]	shared_mem_bytes - Number of bytes for shared memory.
		 *	@param[in]	args - Kernel launch arguments (by value).
		 *	@note		The returned ConfigFunctor is a temporary object that should be used immediately to configure and launch the kernel.
		 *				It encapsulates all necessary information for the kernel launch, including the kernel function, its arguments,
		 *				and any specified dependencies.
		 *	@example	graph.launch(KernelAdd, { d1, d2 }, grid_dim, block_dim, shared_mem)(result, a, b, num);
		 *	@warning	Only available in *.cu files.
		 */
		template<typename... Args> NS_NODISCARD auto launch(KernelFunc<Args...> func, Span<const ExecDep> dependencies, const dim3 & grid_dim, const dim3 & block_dim, unsigned int shared_mem = 0);
		template<typename... Args> NS_NODISCARD auto launch(KernelFunc<Args...> func, const dim3 & grid_dim, const dim3 & block_dim, unsigned int shared_mem = 0);

	private:

		struct NodeInfo
		{
			using ApplyFunc = std::function<void(cudaGraph_t, cudaGraphNode_t &, const cudaGraphNode_t *, size_t)>;

			const void *					func = nullptr;
			std::unordered_set<int>			dep_indices;
			std::vector<char>				params;
			ApplyFunc						apply;
			cudaGraphNode_t					graph_node = nullptr;
			bool							modified = true;
		};

		template<typename... Args> ExecDep launch_kernel(KernelFunc<Args...> func, Span<const ExecDep> dependencies, const dim3 & grid_dim, const dim3 & block_dim, unsigned int shared_mem, Args... args);

		NS_API void cache_dependencies(Span<const ExecDep> dependencies);
		NS_API ExecDep copy_strided(void * dst, const void * src, const detail::CopyRegion & region, size_t element_size, Span<const ExecDep> dependencies);

		//	Keep the arguments used to recreate a node in sync with its parameter cache.
		template<typename Func> ExecDep record_node(const void * func, Span<const ExecDep> dependencies, const void * params, size_t bytes, Func apply)
		{
			this->cache_dependencies(dependencies);

			if (indicator_ == nodes_.size())
				nodes_.emplace_back();

			auto & node = nodes_[indicator_];
			const bool changed = node.func != func || node.dep_indices != dep_indices_cache_;
			if (changed || node.params.size() != bytes || (bytes && std::memcmp(node.params.data(), params, bytes) != 0))
			{
				node.apply = std::move(apply);
				node.params.resize(bytes);

				if (bytes)
					std::memcpy(node.params.data(), params, bytes);

				node.modified = true;
				is_param_chg_ = true;

				if (changed)
				{
					node.func = func;
					node.dep_indices = dep_indices_cache_;
					is_topo_chg_ = true;
				}
			}

			return ExecDep{ id_, static_cast<int>(indicator_++) };
		}

	private:

		const uint64_t						id_;
		std::vector<NodeInfo>				nodes_;
		std::unordered_set<int>				dep_indices_cache_;
		std::vector<cudaGraphNode_t>		dep_handles_cache_;

		cudaGraph_t							graph_ = nullptr;
		cudaGraphExec_t						graph_exec_ = nullptr;
		Stream *							immediate_launch_stream_ = nullptr;
		Device *							device_ = nullptr;
		bool								is_topo_chg_ = false;
		bool								is_param_chg_ = false;
		size_t								indicator_ = 0;
	};
}
