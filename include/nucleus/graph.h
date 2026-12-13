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


		/**
		 *	@brief		Sets memory to a specified value across a range, with dependency tracking.
		 *	@param[in]	values - Pointer to the memory location to set.
		 *	@param[in]	value - Value to set at the memory location.
		 *	@param[in]	count - Number of elements to set.
		 *	@param[in]	dependencies - Dependencies that must be resolved before this operation can start.
		 *	@return		ExecDep representing the dependency handle for the launched kernel.
		 */
		template<typename Type> ExecDep memset(Type * values, Type value, size_t count, Span<const ExecDep> dependencies = {});


		/**
		 *	@brief		Copies memory from source to destination, with dependency tracking.
		 *	@param[in]	dst - Destination memory address.
		 *	@param[in]	src - Source memory address.
		 *	@param[in]	count - Number of elements to copy.
		 *	@param[in]	dependencies - Dependencies that must be resolved before this operation can start.
		 *	@return		ExecDep representing the dependency handle for the launched kernel.
		 */
		template<typename Type> ExecDep memcpy(Type * dst, const Type * src, size_t count, Span<const ExecDep> dependencies = {})
		{
			return this->memcpy_void(dst, src, sizeof(Type) * count, dependencies);
		}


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
	private:
		template<typename... Args> ExecDep launch_kernel(KernelFunc<Args...> func, Span<const ExecDep> dependencies, const dim3 & grid_dim, const dim3 & block_dim, unsigned int shared_mem, Args... args);
	public:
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

		NS_API void cache_dependencies(Span<const ExecDep> dependencies);
		NS_API ExecDep memcpy_void(void * dst, const void * src, size_t bytes, Span<const ExecDep> dependencies);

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
