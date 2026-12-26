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

#include <atomic>
#include <fstream>
#include <algorithm>
#include <cuda_runtime_api.h>

NS_USING_NAMESPACE

static const char empty_node = 0;
static const char memcpy_node = 1;
static const char memset_node = 2;
static const char pitched_copy_node = 3;


static void check_graph_error(cudaError_t err)
{
	if (err != cudaSuccess)
		throw static_cast<ErrorCode>(err);
}


//	Zero is reserved for empty handles. Graph addresses and node indices can both be reused.
static uint64_t next_recording_id()
{
	static std::atomic<uint64_t> next{ 1 };

	return next.fetch_add(1, std::memory_order_relaxed);
}


Graph::Graph() : recording_(std::make_shared<Recording>(*this, next_recording_id()))
{
	dep_indices_cache_.reserve(32);
	dep_handles_cache_.reserve(32);
}


Graph::Dep Graph::barrier(Span<const Dep> dependencies)
{
	if (immediate_launch_stream_ != nullptr)
		return {};

	return this->record_node(&empty_node, dependencies, nullptr, 0,
		[](cudaGraph_t graph, cudaGraphNode_t & node, const cudaGraphNode_t * deps, size_t count)
		{
			check_graph_error(cudaGraphAddEmptyNode(&node, graph, deps, count));
		});
}


Graph::Dep Graph::memcpy(void * dst, const void * src, size_t bytes, Span<const Dep> dependencies)
{
	if (bytes == 0)
		return this->barrier(dependencies);

	if (immediate_launch_stream_ != nullptr)
	{
		immediate_launch_stream_->memcpy(dst, src, bytes);

		return {};
	}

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


Graph::Dep Graph::memcpy_3d(void * dst, size_t dst_pitch, size_t dst_height, const void * src, size_t src_pitch, size_t src_height, size_t width, size_t height, size_t depth, Span<const Dep> dependencies)
{
	if (width == 0 || height == 0 || depth == 0)
		return this->barrier(dependencies);

	if (immediate_launch_stream_ != nullptr)
	{
		immediate_launch_stream_->memcpy_3d(dst, dst_pitch, dst_height, src, src_pitch, src_height, width, height, depth);

		return {};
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


Graph::Dep Graph::memset(void * address, int value, size_t bytes, Span<const Dep> dependencies)
{
	if (bytes == 0)
		return this->barrier(dependencies);

	if (immediate_launch_stream_ != nullptr)
	{
		immediate_launch_stream_->memset(address, value, bytes);

		return {};
	}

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


void Graph::cache_dependencies(Span<const Dep> dependencies)
{
	dep_indices_cache_.clear();

	for (auto dep : dependencies)
		if (this->contains(dep))
			dep_indices_cache_.emplace(dep.index_);
}


void Graph::execute(Stream & stream)
{
	if (immediate_launch_stream_ != nullptr)
		return;

	stream.device()->set_current();

	if (device_ != stream.device() || indicator_ != nodes_.size() || graph_ == nullptr)
		is_topo_chg_ = true;

	if (!is_topo_chg_ && !is_param_chg_ && graph_exec_ != nullptr)
	{
		stream.launch_graph(graph_exec_);

		++stats_.replay_count;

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

		device_ = stream.device();

		is_topo_chg_ = false;
	}

	is_param_chg_ = false;

	if (graph_exec_ != nullptr)
	{
		for (auto & node : nodes_)
			node.modified = false;

		stream.launch_graph(graph_exec_);

		if (instantiate)
			++stats_.instantiate_count;
		else
			++stats_.update_count;
	}
}


Graph::Stats Graph::stats() const noexcept
{
	Stats result = stats_;
	result.node_count = indicator_;

	for (size_t i = 0; i < indicator_; ++i)
		result.edge_count += nodes_[i].dep_indices.size();

	return result;
}


void Graph::set_name(Dep dep, const char * name)
{
	if (!this->contains(dep))
		return;

	if (names_.size() <= dep.index_)
		names_.resize(dep.index_ + 1);

	names_[dep.index_] = name;
}


bool Graph::dump_dot(const char * path) const
{
	std::ofstream out(path);

	if (!out)
		return false;

	out << "digraph Nucleus {\n";
	std::vector<size_t> deps;

	for (size_t i = 0; i < indicator_; ++i)
	{
		const auto & node = nodes_[i];
		const char * type = "kernel";
		if (node.func == &empty_node)				type = "barrier";
		else if (node.func == &memset_node)			type = "memset";
		else if (node.func == &memcpy_node)			type = "memcpy";
		else if (node.func == &pitched_copy_node)	type = "memcpy_3d";

		out << "\tn" << i << " [label=\"" << i << ": " << type;

		if (i < names_.size() && !names_[i].empty())
		{
			out << "\\n";

			for (char c : names_[i])
			{
				switch (c)
				{
				case '"':	out << "\\\"";	break;
				case '\\':	out << "\\\\";	break;
				case '\n':	out << "\\n";	break;
				case '\r':	break;
				default:	out << c;		break;
				}
			}
		}
		out << "\"];\n";

		deps.assign(node.dep_indices.begin(), node.dep_indices.end());

		std::sort(deps.begin(), deps.end());

		for (auto dep : deps)
			out << "\tn" << dep << " -> n" << i << ";\n";
	}

	out << "}\n";
	out.close();

	return !out.fail();
}


void Graph::restart()
{
	recording_->id = next_recording_id();

	immediate_launch_stream_ = nullptr;

	indicator_ = 0;

	names_.clear();
}


void Graph::restart(Stream & stream)
{
	this->restart();

	immediate_launch_stream_ = &stream;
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
