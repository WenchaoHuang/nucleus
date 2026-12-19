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

#include "graph.h"
#include "logger.h"
#include "stream.h"
#include "device.h"

#include <cuda_runtime_api.h>

NS_USING_NAMESPACE

static const char pitched_copy_node = 2;

static void check_graph_error(cudaError_t err)
{
	if (err != cudaSuccess)
		throw static_cast<ErrorCode>(err);
}


Graph::Graph() : id_(std::hash<void*>{}(this))
{
	dep_indices_cache_.reserve(32);
	dep_handles_cache_.reserve(32);
}


ExecDep Graph::barrier(Span<const ExecDep> dependencies)
{
	if (immediate_launch_stream_ != nullptr)
		return ExecDep{ id_, -1 };

	static const char empty_node = 0;

	return this->record_node(&empty_node, dependencies, nullptr, 0,
		[](cudaGraph_t graph, cudaGraphNode_t & node, const cudaGraphNode_t * deps, size_t count)
		{
			check_graph_error(cudaGraphAddEmptyNode(&node, graph, deps, count));
		});
}


ExecDep Graph::memcpy(void * dst, const void * src, size_t bytes, Span<const ExecDep> dependencies)
{
	if (bytes == 0)
		return this->barrier(dependencies);

	if (immediate_launch_stream_ != nullptr)
	{
		immediate_launch_stream_->memcpy(dst, src, bytes);

		return ExecDep{ id_, -1 };
	}

	static const char memcpy_node = 1;
	const size_t params[] = { reinterpret_cast<size_t>(dst), reinterpret_cast<size_t>(src), bytes };

	return this->record_node(&memcpy_node, dependencies, params, sizeof(params),
		[=](cudaGraph_t graph, cudaGraphNode_t & node, const cudaGraphNode_t * deps, size_t count)
		{
			if (node == nullptr)
				check_graph_error(cudaGraphAddMemcpyNode1D(&node, graph, deps, count, dst, src, bytes, cudaMemcpyDefault));
			else
				check_graph_error(cudaGraphMemcpyNodeSetParams1D(node, dst, src, bytes, cudaMemcpyDefault));
		});
}


ExecDep Graph::memcpy_3d(void * dst, size_t dst_pitch, size_t dst_height, const void * src, size_t src_pitch, size_t src_height, size_t width, size_t height, size_t depth, Span<const ExecDep> dependencies)
{
	if (width == 0 || height == 0 || depth == 0)
		return this->barrier(dependencies);

	if (immediate_launch_stream_ != nullptr)
	{
		immediate_launch_stream_->memcpy_3d(dst, dst_pitch, dst_height, src, src_pitch, src_height, width, height, depth);

		return ExecDep{ id_, -1 };
	}

	const size_t params[] = { reinterpret_cast<size_t>(dst), dst_pitch, dst_height, reinterpret_cast<size_t>(src), src_pitch, src_height, width, height, depth };

	return this->record_node(&pitched_copy_node, dependencies, params, sizeof(params),
		[=](cudaGraph_t graph, cudaGraphNode_t & node, const cudaGraphNode_t * deps, size_t count)
		{
			cudaMemcpy3DParms copy = {};
			copy.dstPtr = { dst, dst_pitch, width, dst_height };
			copy.srcPtr = { const_cast<void*>(src), src_pitch, width, src_height };
			copy.extent = { width, height, depth };
			copy.kind = cudaMemcpyDefault;

			if (node == nullptr)
				check_graph_error(cudaGraphAddMemcpyNode(&node, graph, deps, count, &copy));
			else
				check_graph_error(cudaGraphMemcpyNodeSetParams(node, &copy));
		});
}


ExecDep Graph::memset(void * address, int value, size_t bytes, Span<const ExecDep> dependencies)
{
	if (bytes == 0)
		return this->barrier(dependencies);

	if (immediate_launch_stream_ != nullptr)
	{
		immediate_launch_stream_->memset(address, value, bytes);

		return ExecDep{ id_, -1 };
	}

	static const char memset_node = 3;
	const byte pattern = static_cast<byte>(value);
	const size_t params[] = { reinterpret_cast<size_t>(address), pattern, bytes };

	return this->record_node(&memset_node, dependencies, params, sizeof(params),
		[=](cudaGraph_t graph, cudaGraphNode_t & node, const cudaGraphNode_t * deps, size_t count)
		{
			cudaMemsetParams fill = {};
			fill.dst = address;
			fill.value = pattern;
			fill.elementSize = 1;
			fill.width = bytes;
			fill.height = 1;

			if (node == nullptr)
				check_graph_error(cudaGraphAddMemsetNode(&node, graph, deps, count, &fill));
			else
				check_graph_error(cudaGraphMemsetNodeSetParams(node, &fill));
		});
}


void Graph::cache_dependencies(Span<const ExecDep> dependencies)
{
	dep_indices_cache_.clear();

	for (auto dep : dependencies)
		if (dep.Index != -1)
			dep_indices_cache_.emplace(dep.Index);
}


void Graph::execute(Stream * stream)
{
	if (immediate_launch_stream_ != nullptr)
		return;

	stream->device()->set_current();

	if (device_ != stream->device() || indicator_ != nodes_.size() || graph_ == nullptr)
		is_topo_chg_ = true;

	if (!is_topo_chg_ && !is_param_chg_ && graph_exec_ != nullptr)
	{
		stream->launch_graph(graph_exec_);

		return;
	}

	if (is_topo_chg_)
	{
		if (graph_ != nullptr)
		{
			check_graph_error(cudaGraphDestroy(graph_));

			graph_ = nullptr;
		}

		nodes_.resize(indicator_);

		if (!nodes_.empty())
			check_graph_error(cudaGraphCreate(&graph_, 0));
	}

	bool instantiate = is_topo_chg_ || graph_exec_ == nullptr;

	for (auto & node : nodes_)
	{
		if (is_topo_chg_)
		{
			node.graph_node = nullptr;
			dep_handles_cache_.clear();

			for (auto index : node.dep_indices)
				dep_handles_cache_.push_back(nodes_[index].graph_node);

			node.apply(graph_, node.graph_node, dep_handles_cache_.data(), dep_handles_cache_.size());
		}
		else if (node.modified)
		{
			node.apply(graph_, node.graph_node, nullptr, 0);

			// CUDA can change the recorded pitch or extent but cannot update that executable node.
			if (node.func == &pitched_copy_node)
				instantiate = true;
		}
	}

	if (!instantiate && is_param_chg_)
	{
		cudaGraphExecUpdateResultInfo result = {};

		cudaError_t err = cudaGraphExecUpdate(graph_exec_, graph_, &result);

		if (err == cudaErrorGraphExecUpdateFailure)
		{
			//	Some parameter changes (e.g. copy direction) require a new executable.
			cudaGetLastError();

			instantiate = true;
		}
		else
			check_graph_error(err);
	}

	if (instantiate)
	{
		if (graph_exec_ != nullptr)
		{
			check_graph_error(cudaGraphExecDestroy(graph_exec_));

			graph_exec_ = nullptr;
		}

		if (graph_ != nullptr)
			check_graph_error(cudaGraphInstantiate(&graph_exec_, graph_, 0));

		device_ = stream->device();

		is_topo_chg_ = false;
	}

	is_param_chg_ = false;

	if (graph_exec_ != nullptr)
	{
		for (auto & node : nodes_)
			node.modified = false;

		stream->launch_graph(graph_exec_);
	}
}


void Graph::restart(Stream * immediate_launch_stream)
{
	immediate_launch_stream_ = immediate_launch_stream;

	indicator_ = 0;
}


Graph::~Graph()
{
	if (graph_exec_ != nullptr)
	{
		cudaError_t err = cudaGraphExecDestroy(graph_exec_);

		NS_ERROR_LOG_IF(err != cudaSuccess, "%s.", cudaGetErrorString(err));
	}
	if (graph_ != nullptr)
	{
		cudaError_t err = cudaGraphDestroy(graph_);

		NS_ERROR_LOG_IF(err != cudaSuccess, "%s.", cudaGetErrorString(err));
	}
}
