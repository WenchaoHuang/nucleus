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

#include <nucleus/array.h>
#include <nucleus/graph.h>
#include <nucleus/device.h>
#include <nucleus/stream.h>
#include <nucleus/runtime.h>
#include <nucleus/launch_utils.cuh>

#include <stdexcept>

/*********************************************************************************
********************************    test_graph    ********************************
*********************************************************************************/

__global__ void Test(unsigned int num, unsigned int num2)
{
	CUDA_for(i, num);
}

__global__ void Test0()
{
	CUDA_for(i, 1);
}

__global__ void add_value(int * value, int increment)
{
	*value += increment;
}

static void test_graph_replay(ns::Stream & stream)
{
	ns::Graph graph;
	ns::Array<int> data(stream.device()->default_allocator(), 1);
	ns::Array<int> host(std::make_shared<ns::HostAllocator>(), 3);
	host[0] = 5;
	host[1] = 11;

	auto replay = [&](int index, int increment, bool extra_node)
	{
		host[2] = 0;
		graph.restart();
		auto copy = graph.memcpy(data.data(), host.data() + index, 1);
		auto add = graph.launch(add_value, { copy }, 1, 1)(data.data(), increment);
		if (extra_node)
			add = graph.barrier({ add });

		graph.memcpy(host.data() + 2, data.data(), 1, { add });
		graph.execute(&stream);
		stream.sync();
		if (host[2] != host[index] + increment)
			throw std::runtime_error("Stale CUDA graph parameters");
	};

	replay(0, 2, false);
	replay(1, 4, false);
	replay(1, 4, true);
	replay(0, 6, false);

	graph.restart();
	graph.execute(&stream);
	graph.restart();
	auto dep = graph.memset(data.data(), 17, 1);
	dep = graph.memcpy<int>(nullptr, nullptr, 0, { dep });
	dep = graph.launch(add_value, { dep }, 0, 1)(data.data(), 2);
	graph.memcpy(host.data() + 2, data.data(), 1, { dep, dep });
	graph.execute(&stream);
	graph.execute(&stream);
	stream.sync();
	if (host[2] != 17)
		throw std::runtime_error("Incorrect empty graph dependency");

	graph.restart(&stream);
	graph.launch(add_value, 1, 1)(data.data(), 3);
	graph.memcpy(host.data() + 2, data.data(), 1);
	graph.execute(&stream);
	stream.sync();
	if (host[2] != 20)
		throw std::runtime_error("Incorrect immediate launch");

	replay(1, 3, true);
}

void test_graph()
{
	auto device = ns::Runtime::device(0);
	auto stream = &device->default_stream();

	test_graph_replay(*stream);

	std::vector<int>	input(100, 5);
	std::vector<int>	output(100);

	ns::Graph graph;
	graph.restart();
	auto d1 = graph.memcpy(output.data(), input.data(), input.size());
	auto d2 = graph.barrier({ d1 });
	auto d3 = graph.launch(Test, { d2 }, 1, 128)(2, 10);
	auto d4 = graph.launch(Test, { d2 }, 1, 128)(2, 20);
	auto d5 = graph.launch(Test, { d3 }, 1, 128)(2, 30);
	auto d6 = graph.launch(Test0, { d2, d3 }, 1, 128)();
	auto d7 = graph.memcpy(output.data(), input.data(), 1, { d6, d5 });

	graph.execute(stream);
	graph.execute(stream);
	graph.execute(stream);

	device->sync();

	graph.restart();
	d1 = graph.memcpy(output.data(), input.data(), input.size());
	d2 = graph.barrier({ d1 });
	d3 = graph.launch(Test, { d2 }, 1, 128)(2, 22);
	d4 = graph.launch(Test, { d2 }, 1, 128)(2, 20);
	d5 = graph.launch(Test, { d3 }, 1, 128)(2, 30);
	d6 = graph.launch(Test0, { d2, d3 }, 1, 128)();
	d7 = graph.memcpy(output.data(), input.data(), 1, { d5 });
	graph.execute(stream);

	device->sync();
}
