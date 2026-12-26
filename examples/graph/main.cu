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

#include <cstdio>
#include <memory>
#include <cstdlib>
#include <cinttypes>
#include <filesystem>

#include <nucleus/array.h>
#include <nucleus/graph.h>
#include <nucleus/device.h>
#include <nucleus/stream.h>
#include <nucleus/runtime.h>
#include <nucleus/allocator.h>
#include <nucleus/launch_utils.cuh>

/*********************************************************************************
**********************************    graph    ***********************************
*********************************************************************************/

__global__ void scale(dev::Span<int> values, int factor)
{
	CUDA_for(i, values.size());

	values[i] *= factor;
}


__global__ void add(dev::Span<int> result, dev::Span<const int> a, dev::Span<const int> b)
{
	CUDA_for(i, result.size());

	result[i] = a[i] + b[i];
}


// One warp sums the vector without a separate initialization node.
__global__ void reduce_sum(dev::Span<int> sum, dev::Span<const int> values)
{
	int value = 0;

	for (size_t i = threadIdx.x; i < values.size(); i += warpSize)
		value += values[i];

	for (int offset = warpSize / 2; offset > 0; offset /= 2)
		value += __shfl_down_sync(0xffffffff, value, offset);

	if (threadIdx.x == 0)
		sum[0] = value;
}


int main()
{
	auto device = ns::Runtime::device(0);
	auto & stream = device->default_stream();
	auto host_alloc = std::make_shared<ns::HostAllocator>();
	auto dev_alloc = device->default_allocator();

	constexpr int count = 256;
	ns::Array<int> host_a(host_alloc, count), host_b(host_alloc, count);
	ns::Array<int> host_result(host_alloc, count), host_sum(host_alloc, 1);
	ns::Array<int> a(dev_alloc, count), b(dev_alloc, count);
	ns::Array<int> result(dev_alloc, count), sum(dev_alloc, 1);

	for (int i = 0; i < count; i++)
	{
		host_a[i] = i;
		host_b[i] = count - i;
	}

	ns::Graph graph;

	// Change only the scale of A between recordings.
	for (int factor = 1; factor <= 11; factor++)
	{
		graph.restart();

		auto upload_a = graph.copy(a.span(), host_a);
		auto upload_b = graph.copy(b.span(), host_b);
		auto scale_a = graph.launch(scale, { upload_a }, 1, count)(a.span(), factor);
		auto scale_b = graph.launch(scale, { upload_b }, 1, count)(b.span(), 2);
		auto combine = graph.launch(add, { scale_a, scale_b }, 1, count)(result.span(), a.cspan(), b.cspan());

		// Both branches read the result. Only the scalar download waits for the reduction.
		auto reduce = graph.launch(reduce_sum, { combine }, 1, 32)(sum.span(), result.cspan());
		auto download_result = graph.copy(host_result, result.cspan(), { combine });
		auto download_sum = graph.copy(host_sum, sum.cspan(), { reduce });

		graph.set_name(upload_a, "Upload A");
		graph.set_name(upload_b, "Upload B");
		graph.set_name(scale_a, "Scale A");
		graph.set_name(scale_b, "Scale B");
		graph.set_name(combine, "Vector Add");
		graph.set_name(reduce, "Reduce");
		graph.set_name(download_result, "Download Result");
		graph.set_name(download_sum, "Download Sum");

		graph.execute(stream);

		// Replay each updated graph. The uploads restore both inputs on every launch.
		if (factor > 1)
		{
			for (int replay = 0; replay < 100; replay++)
				graph.execute(stream);
		}

		stream.sync();

		int expected_sum = 0;
		for (int i = 0; i < count; i++)
		{
			const int expected = factor * host_a[i] + 2 * host_b[i];
			if (host_result[i] != expected)
				return EXIT_FAILURE;

			expected_sum += expected;
		}

		if (host_sum[0] != expected_sum)
			return EXIT_FAILURE;
	}

	const auto stats = graph.stats();
	printf("Graph Statistics\n");
	printf("  Nodes          %zu\n", stats.node_count);
	printf("  Edges          %zu\n", stats.edge_count);
	printf("  Instantiations %" PRIu64 "\n", stats.instantiate_count);
	printf("  Updates        %" PRIu64 "\n", stats.update_count);
	printf("  Replays        %" PRIu64 "\n", stats.replay_count);

	const auto path = std::filesystem::absolute("graph.dot").string();
	if (!graph.dump_dot(path.c_str()))
	{
		fprintf(stderr, "Failed to write %s\n", path.c_str());
		return EXIT_FAILURE;
	}

	printf("Graph written to %s\n", path.c_str());

	return EXIT_SUCCESS;
}
