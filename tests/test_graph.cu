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
#include <nucleus/array_3d.h>
#include <nucleus/launch_utils.cuh>

#include <chrono>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <stdexcept>

/*********************************************************************************
********************************    test_graph    ********************************
*********************************************************************************/

template<typename Dst, typename Src> concept can_graph_copy = requires(ns::Graph & graph, Dst dst, Src src, ns::Graph::Dep dep)
{
	graph.copy(dst, src, { dep });
};

template<typename Type> concept can_graph_memcpy = requires(ns::Graph & graph, Type * dst, const Type * src)
{
	graph.memcpy(dst, src, 4);
};

template<typename Type> concept can_graph_restart = requires(ns::Graph & graph, Type & stream)
{
	graph.restart(stream);
};

template<typename Type> concept can_graph_execute = requires(ns::Graph & graph, Type & stream)
{
	graph.execute(stream);
};

static_assert(can_graph_restart<ns::Stream> && !can_graph_restart<ns::Stream*>);
static_assert(can_graph_execute<ns::Stream> && !can_graph_execute<ns::Stream*>);
static_assert(std::is_same_v<decltype(ns::Graph{}.barrier()), ns::Graph::Dep>);
static_assert(std::is_trivially_copyable_v<ns::Graph::Dep>);
static_assert(std::is_nothrow_default_constructible_v<ns::Graph::Dep>);
static_assert(!std::is_constructible_v<ns::Graph::Dep, uint64_t, size_t>);
static_assert(can_graph_memcpy<void> && !can_graph_memcpy<int>);
static_assert(can_graph_copy<dev::Span<float>, dev::Span<const int, 4>>);
static_assert(can_graph_copy<dev::Span2D<float, 3, 2>, dev::Span2D<const int>>);
static_assert(!can_graph_copy<dev::Span2D<const int>, dev::Span2D<int>>);
static_assert(!can_graph_copy<dev::Span2D<int>, dev::Span3D<int>>);
static_assert(!can_graph_copy<dev::Span<int>, ns::Span<const float>>);
static_assert(!can_graph_copy<ns::Span<float>, dev::Span<int>>);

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


//!	@brief		Handles and saved launchers belong to one recording, including before the first restart.
static void test_graph_lifetimes(ns::Stream & stream)
{
	ns::Array<int> data(stream.device()->default_allocator(), 1);
	ns::Array<int> host(std::make_shared<ns::HostAllocator>(), 1);
	ns::Graph graph, other;
	auto previous = graph.barrier();
	auto foreign = other.barrier();
	auto root = graph.launch(Test0, 1, 1);
	if (!graph.contains(previous) || graph.contains(foreign) || graph.contains({}))
		throw std::runtime_error("Incorrect graph dependency ownership");

	graph.restart();
	//	Both old handles have the same node index as the new root.
	auto init = graph.fill(data.span(), 5, { previous, foreign, {} });
	if (graph.contains(previous) || !graph.contains(init) || root() != ns::Graph::Dep{})
		throw std::runtime_error("A previous recording survived restart");

	auto add = graph.launch(add_value, { init, init }, 1, 1);
	auto first = add(data.data(), 2);
	auto prepare = [&]()
	{
		ns::Graph::Dep deps[] = { first, init, {} };
		return graph.launch(add_value, deps, 1, 1);
	};
	auto second = prepare();
	auto saved = second;
	auto sum = saved(data.data(), 3);
	graph.copy(host.data(), data.data(), 1, { sum });
	graph.execute(stream);
	graph.execute(stream);
	stream.sync();
	if (host[0] != 10 || !graph.contains(sum))
		throw std::runtime_error("Incorrect saved graph launch");

	graph.restart(stream);
	add(data.data(), 100);
	auto direct = graph.launch(add_value, 1, 1);
	if (direct(data.data(), 1) != ns::Graph::Dep{})
		throw std::runtime_error("Immediate launch returned a graph node");
	graph.copy(host.data(), data.data(), 1);
	stream.sync();
	if (host[0] != 11)
		throw std::runtime_error("An expired launcher submitted work in immediate mode");

	graph.restart();
	auto expired = []()
	{
		ns::Graph local;
		return local.launch(Test0, { local.barrier() }, 1, 1);
	}();
	if (direct(data.data(), 1) != ns::Graph::Dep{} || expired() != ns::Graph::Dep{})
		throw std::runtime_error("An expired launcher recorded a node");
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
		auto copy = graph.copy(data.data(), host.data() + index, 1);
		auto add = graph.launch(add_value, { copy }, 1, 1)(data.data(), increment);
		if (extra_node)
			add = graph.barrier({ add });

		graph.copy(host.data() + 2, data.data(), 1, { add });
		graph.execute(stream);
		stream.sync();
		if (host[2] != host[index] + increment)
			throw std::runtime_error("Stale CUDA graph parameters");
	};

	replay(0, 2, false);
	replay(1, 4, false);
	replay(1, 4, true);
	replay(0, 6, false);

	graph.restart();
	graph.execute(stream);
	graph.restart();
	auto dep = graph.fill(data.data(), 17, 1);
	dep = graph.memcpy(nullptr, nullptr, 0, { dep });
	dep = graph.memset(nullptr, 1, 0, { dep });
	dep = graph.fill(data.subspan(1), 0, { dep });
	dep = graph.launch(add_value, { dep }, 0, 1)(data.data(), 2);
	graph.copy(host.data() + 2, data.data(), 1, { dep, dep });
	graph.execute(stream);
	graph.execute(stream);
	stream.sync();
	if (host[2] != 17)
		throw std::runtime_error("Incorrect empty graph dependency");

	graph.restart(stream);
	graph.launch(add_value, 1, 1)(data.data(), 3);
	graph.copy(host.data() + 2, data.data(), 1);
	graph.execute(stream);
	stream.sync();
	if (host[2] != 20)
		throw std::runtime_error("Incorrect immediate launch");

	replay(1, 3, true);
}


//!	@brief		Checks byte counts, element counts, typed conversion and parameter updates.
static void test_graph_transfers(ns::Stream & stream)
{
	auto allocator = stream.device()->default_allocator();
	auto pinned = std::make_shared<ns::HostAllocator>();
	ns::Array<int> input(pinned, 4);
	ns::Array<int> data(allocator, 6);
	ns::Array<double> converted(allocator, 6);
	ns::Array<double> result(pinned, 6);
	ns::Graph graph;

	for (size_t i = 0; i < input.size(); ++i)
		input[i] = static_cast<int>(i) + 1;

	auto run = [&](int value, bool immediate)
	{
		if (immediate)
			graph.restart(stream);
		else
			graph.restart();

		auto dep = graph.memset(data.span(), 0x100 + value);
		dep = graph.copy(data.subspan<4>(1), ns::Span<const int>(input), { dep });
		dep = graph.fill(data.subspan<2>(2), value, { dep }, 32);
		dep = graph.memset(data.data() + 4, 0, sizeof(int), { dep });
		dep = graph.copy(converted.span(), data.cspan(), { dep });
		graph.copy(ns::Span<double>(result), converted.cspan(), { dep });

		for (int pass = 0; pass < 2; ++pass)
		{
			graph.execute(stream);
			stream.sync();
			const int pattern = 0x01010101 * value;
			const int expected[] = { pattern, input[0], value, value, 0, pattern };

			for (size_t i = 0; i < result.size(); ++i)
				if (result[i] != expected[i])
					throw std::runtime_error("Incorrect graph copy or fill");
		}
	};

	run(2, false);
	run(3, false);
	run(4, true);
	run(5, false);
}


//!	@brief		Replays pitched copies with changing offsets and preserves the parent slice pitches.
static void test_graph_subspan(ns::Stream & stream)
{
	auto allocator = stream.device()->default_allocator();
	ns::Array3D<int> src(allocator, 6, 4, 3);
	ns::Array3D<int> temp(allocator, 7, 5, 4);
	ns::Array3D<float> dst(allocator, 8, 6, 4);
	ns::Array<float> result(std::make_shared<ns::HostAllocator>(), dst.size());
	ns::Graph graph;

	auto run = [&](size_t offset, int value, bool immediate)
	{
		if (immediate)
			graph.restart(stream);
		else
			graph.restart();

		auto init = graph.fill(src.span(), value);
		auto plane = graph.fill(src.span()[1], value + 1, { init });
		auto clear = graph.fill(dst.span(), -1.0f);
		auto box = temp.subspan(1, 1, 0).subspan<3, ns::dyn, 2>(offset, 1, 1, 2);
		auto copy = graph.copy(box, src.csubspan<3, 2, 2>(1, 1, 0), { plane });
		auto patch = graph.fill(box.subspan<1, 2, 2>(1, 0, 0), 42, { copy });
		auto empty = graph.copy(temp.span(), src.csubspan(6, 0, 0), { patch });
		auto convert = graph.copy(dst.subspan(offset, 1, 1), box, { empty, clear });
		graph.memcpy(static_cast<void*>(result.data()), dst.data(), dst.size_bytes(), { convert });
		graph.execute(stream);
		stream.sync();

		for (size_t z = 0; z < dst.depth(); ++z)
			for (size_t y = 0; y < dst.height(); ++y)
				for (size_t x = 0; x < dst.width(); ++x)
				{
					const bool inside = x >= offset && x < offset + 3 && y >= 1 && y <= 2 && z >= 1 && z <= 2;
					const int expected = inside ? (x == offset + 1 ? 42 : value + static_cast<int>(z) - 1) : -1;
					if (result[(z * dst.height() + y) * dst.width() + x] != expected)
						throw std::runtime_error("Incorrect graph subspan copy or fill");
				}
	};

	run(1, 7, false);
	run(1, 12, false);
	run(2, 8, false);
	run(0, 9, true);
	run(1, 10, false);
}


static void test_graph_observability(ns::Stream & stream)
{
	ns::Graph graph;
	ns::Array<int> data(stream.device()->default_allocator(), 1);

	auto check = [&](size_t nodes, size_t edges, uint64_t instances, uint64_t updates, uint64_t replays)
	{
		const auto stats = graph.stats();
		if (stats.node_count != nodes || stats.edge_count != edges || stats.instantiate_count != instances ||
			stats.update_count != updates || stats.replay_count != replays)
			throw std::runtime_error("Incorrect graph statistics");
	};

	auto dump = [&]()
	{
		const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
		const auto path = "nucleus-test-graph-" + std::to_string(stamp) + ".dot";
		if (!graph.dump_dot(path.c_str()))
			throw std::runtime_error("Could not write graph");

		std::ifstream file(path);
		std::string dot(std::istreambuf_iterator<char>{ file }, {});
		file.close();
		std::remove(path.c_str());
		return dot;
	};

	graph.execute(stream);
	check(0, 0, 0, 0, 0);
	auto clear = graph.memset(data.span(), 0);
	auto add = graph.launch(add_value, { clear, clear, {} }, 1, 1)(data.data(), 1);
	graph.set_name(add, "add \"x\"\n\\y");
	check(2, 1, 0, 0, 0);
	if (dump() != "digraph Nucleus {\n"
				  "\tn0 [label=\"0: memset\"];\n"
				  "\tn1 [label=\"1: kernel\\nadd \\\"x\\\"\\n\\\\y\"];\n"
				  "\tn0 -> n1;\n}\n")
		throw std::runtime_error("Incorrect graph DOT output");

	graph.execute(stream);
	graph.restart();
	clear = graph.memset(data.span(), 0);
	add = graph.launch(add_value, { clear }, 1, 1)(data.data(), 1);
	graph.set_name(add, "add again");
	graph.execute(stream);
	check(2, 1, 1, 0, 1);

	graph.restart();
	auto reset = graph.memset(data.span(), 0);
	graph.set_name(clear, "stale");
	if (dump() != "digraph Nucleus {\n\tn0 [label=\"0: memset\"];\n}\n")
		throw std::runtime_error("Stale graph nodes");
	graph.launch(add_value, { reset }, 1, 1)(data.data(), 2);
	if (dump().find("add") != std::string::npos)
		throw std::runtime_error("Stale graph label");
	graph.execute(stream);
	check(2, 1, 1, 1, 1);

	graph.restart();
	graph.barrier();
	graph.execute(stream);
	check(1, 0, 2, 1, 1);
	graph.restart(stream);
	graph.barrier();
	graph.execute(stream);
	check(0, 0, 2, 1, 1);
	if (graph.dump_dot("."))
		throw std::runtime_error("Expected graph file error");
	if (dump() != "digraph Nucleus {\n}\n")
		throw std::runtime_error("Unexpected nodes in immediate mode");
	stream.sync();
}


void test_graph()
{
	auto device = ns::Runtime::device(0);
	auto & stream = device->default_stream();

	test_graph_replay(stream);
	test_graph_subspan(stream);
	test_graph_transfers(stream);
	test_graph_lifetimes(stream);
	test_graph_observability(stream);

	std::vector<int>	input(100, 5);
	std::vector<int>	output(100);

	ns::Graph graph;
	graph.restart();
	auto d1 = graph.copy(output.data(), input.data(), input.size());
	auto d2 = graph.barrier({ d1 });
	auto d3 = graph.launch(Test, { d2 }, 1, 128)(2, 10);
	auto d4 = graph.launch(Test, { d2 }, 1, 128)(2, 20);
	auto d5 = graph.launch(Test, { d3 }, 1, 128)(2, 30);
	auto d6 = graph.launch(Test0, { d2, d3 }, 1, 128)();
	auto d7 = graph.copy(output.data(), input.data(), 1, { d6, d5 });

	graph.execute(stream);
	graph.execute(stream);
	graph.execute(stream);

	device->sync();

	graph.restart();
	d1 = graph.copy(output.data(), input.data(), input.size());
	d2 = graph.barrier({ d1 });
	d3 = graph.launch(Test, { d2 }, 1, 128)(2, 22);
	d4 = graph.launch(Test, { d2 }, 1, 128)(2, 20);
	d5 = graph.launch(Test, { d3 }, 1, 128)(2, 30);
	d6 = graph.launch(Test0, { d2, d3 }, 1, 128)();
	d7 = graph.copy(output.data(), input.data(), 1, { d5 });
	graph.execute(stream);

	device->sync();
}
