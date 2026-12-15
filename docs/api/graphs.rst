CUDA graphs
===========

:header:`graph.h` · :header:`launch_utils.cuh` · :doc:`/tutorials/graph`

Record a directed acyclic graph by issuing operations and passing the
handles of earlier nodes as dependencies. Execute it on a device stream.
Reusing the graph object allows Nucleus to compare later recordings with
the cached topology and parameters.

Recording and submission
------------------------

.. cpp:class:: ns::Graph

	Own the graph description and executable. The buffers referenced by
	node parameters have their own owners and must remain valid during
	all submissions that use them.

	.. cpp:function:: void restart(Stream *immediate_launch_stream = nullptr)

		Begin recording again at the first node. With a stream argument,
		enter immediate mode and submit operations directly to that stream.

	.. cpp:function:: void execute(Stream *stream)

		Build, update or reuse the executable and launch it on this stream.
		The call does not wait for completion. Executing an empty recording
		or executing in immediate mode adds no work.

	.. cpp:function:: ExecDep barrier(Span<const ExecDep> dependencies = {})

		Add a node that joins its predecessors without reading or writing
		application data. A barrier with no predecessors is independent.
		It does not implicitly gather all earlier nodes.

.. cpp:struct:: ns::ExecDep

	A node dependency. Treat it as a handle for the current recording
	of this graph. Obtain fresh handles after ``restart()`` and leave the
	internal ID and node index unchanged.

Node operations
---------------

.. cpp:function:: template<typename T> ExecDep ns::Graph::memcpy(T *dst, const T *src, size_t count, Span<const ExecDep> dependencies = {})

	Copy a contiguous range of typed elements. A zero count creates a
	dependency barrier. For host endpoints prefer long-lived pinned
	memory. Graph nodes retain addresses, so avoid reallocating a host
	vector between recording and replay.

.. cpp:function:: template<typename T> ExecDep ns::Graph::memset(T *values, T value, size_t count, Span<const ExecDep> dependencies = {})

	Use a kernel to assign a typed value to each element. This is the
	graph counterpart to ``Stream::fill``. Include ``launch_utils.cuh``.

.. cpp:function:: template<typename... Args> auto ns::Graph::launch(KernelFunc<Args...> func, Span<const ExecDep> dependencies, const dim3 &grid_dim, const dim3 &block_dim, unsigned int shared_mem = 0)

	Supply the kernel arguments to the returned callable to record a
	kernel node and obtain its dependency handle. Omit the dependency
	argument for a root kernel. A zero launch dimension records a barrier
	in graph mode and preserves the supplied edges.

For a fork followed by a join, compute the two independent branches
first. This fragment uses the buffers and kernel from the
:doc:`replay tutorial </tutorials/graph>`.

.. code-block:: cuda

	graph.restart();
	auto x = graph.memset(a.data(), 2, count);
	auto y = graph.memset(b.data(), 10, count);
	auto ready = graph.barrier({ x, y });
	auto result = graph.launch(add, { ready }, 1, count)(a.span(), b.cspan());
	graph.memcpy(host.data(), a.data(), count, { result });
	graph.execute(&stream);
	stream.sync();

If only one kernel needs both inputs, pass ``{ x, y }`` directly to
``launch``. A separate barrier is convenient when several downstream
nodes share the same set of predecessors.

What changes on replay
----------------------

.. list-table::
	:header-rows: 1
	:widths: 43 57

	* - Change
	  - Action
	* - Same recording and device
	  - Call ``execute`` again. The existing executable can be submitted directly.
	* - New scalar value or buffer address
	  - Restart and record the sequence with new parameters. Nucleus tries to update the executable.
	* - Different nodes, dependencies or device
	  - Nucleus rebuilds the topology as needed. Make sure all buffers are valid on the selected device.
	* - Need a sequential diagnostic run
	  - Pass the stream to ``restart`` and issue the nodes in the required order. Use a parameterless ``restart()`` for the next graph recording.

Changing the contents at a stable address does not require recording a
new pointer. Order those writes before the next graph launch. If an
executable update cannot be applied, Nucleus can instantiate a replacement.
The implementation is in :source:`src/graph.cpp`.
