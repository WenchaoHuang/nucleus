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

Each operation returns a dependency for its successors. A zero-length
transfer, empty fill or empty launch records a barrier with the supplied
dependencies. In immediate mode operations run in submission order.

.. important::

	When migrating older graphs, change element-count calls from ``memcpy``
	to ``copy`` and from ``memset`` to ``fill``. In particular, an old
	``graph.memset(int_ptr, 1, 4)`` call now writes four bytes. Use
	``graph.fill(int_ptr, 1, 4)`` to assign four integers.

.. cpp:function:: template<typename Dst, typename Src> ExecDep ns::Graph::copy(Dst *dst, const Src *src, size_t count, Span<const ExecDep> dependencies = {})

	Copy ``count`` elements. The two-view overload uses the source shape.
	As with :doc:`streams`, a host span and device span must have matching
	trivially copyable elements. Keep host buffers alive at stable addresses
	across replays. Pinned storage is a good choice for repeated transfers.

	Device views may differ in element type and strides. The graph records
	a linear or pitched copy when possible. Conversion kernels apply
	``static_cast<Dst>`` to every value and require device-accessible storage
	on both sides. Include ``launch_utils.cuh`` in a CUDA source file for
	conversions, custom accessors and views with more than three dimensions.

.. cpp:function:: template<typename T> ExecDep ns::Graph::fill(T *values, T value, size_t count, Span<const ExecDep> dependencies = {}, int block_size = 256)

	Assign a typed value to each element using a kernel. A writable
	device view supplies the count. A strided subview leaves the padding
	untouched. Include ``launch_utils.cuh`` in a CUDA source file.

For example, fill an integer tile and convert its contents to floats
while preserving the surrounding elements in the destination.

.. code-block:: cuda

	ns::Array2D<int> src(device->default_allocator(), 6, 4);
	ns::Array2D<float> dst(device->default_allocator(), 8, 5);
	graph.restart();
	auto tile = src.subspan<3, 2>(1, 1);
	auto init = graph.fill(tile, 7);
	auto clear = graph.fill(dst.span(), -1.0f);
	graph.copy(dst.subspan(2, 1), tile, { init, clear });
	graph.execute(&stream);
	stream.sync();

.. cpp:function:: ExecDep ns::Graph::memcpy(void *dst, const void *src, size_t bytes, Span<const ExecDep> dependencies = {})

	Copy bytes between disjoint buffers. When both pointers have the same
	element type, cast one to ``void *`` or ``const void *`` for byte counts.

.. cpp:function:: ExecDep ns::Graph::memcpy_2d(void *dst, size_t dst_pitch, const void *src, size_t src_pitch, size_t width, size_t height, Span<const ExecDep> dependencies = {})

	Specify width and pitches in bytes and height in rows.

.. cpp:function:: ExecDep ns::Graph::memcpy_3d(void *dst, size_t dst_pitch, size_t dst_height, const void *src, size_t src_pitch, size_t src_height, size_t width, size_t height, size_t depth, Span<const ExecDep> dependencies = {})

	Specify width and pitches in bytes. Each buffer supplies its full
	slice height in rows. The final height and depth specify the number
	of rows and slices to copy.

.. cpp:function:: ExecDep ns::Graph::memset(void *address, int value, size_t bytes, Span<const ExecDep> dependencies = {})

	Repeat the low byte of ``value`` across a device buffer. A packed
	``dev::Span``, ``dev::Span2D`` or ``dev::Span3D`` supplies the byte count.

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
	auto x = graph.fill(a.span(), 2);
	auto y = graph.fill(b.span(), 10);
	auto ready = graph.barrier({ x, y });
	auto result = graph.launch(add, { ready }, 1, count)(a.span(), b.cspan());
	graph.copy(host, a.cspan(), { result });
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
	* - New kernel argument or linear buffer address
	  - Restart and record the sequence with new parameters. Nucleus tries to update the executable.
	* - Changed address, pitch or extent of a pitched copy
	  - Nucleus updates the recorded copy and instantiates a new executable. Replaying the same region reuses that executable.
	* - Different nodes, dependencies or device
	  - Nucleus rebuilds the topology as needed. Make sure all buffers are valid on the selected device.
	* - Need a sequential diagnostic run
	  - Pass the stream to ``restart`` and issue the nodes in the required order. Use a parameterless ``restart()`` for the next graph recording.

Changing the contents at a stable address does not require recording a
new pointer. Order those writes before the next graph launch. If an
executable update cannot be applied, Nucleus can instantiate a replacement.
The implementation is in :source:`src/graph.cpp`.
