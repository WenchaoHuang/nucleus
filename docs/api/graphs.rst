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

	.. cpp:function:: void restart()

		Begin a new recording, leaving immediate mode if active. Both
		overloads invalidate all previous handles and launchers.

	.. cpp:function:: void restart(Stream &stream)

		Enter immediate mode and submit operations directly to the stream
		in call order. Keep the stream alive while issuing these operations.

	.. cpp:function:: bool contains(Dep dep) const noexcept

		Return true if the handle identifies a node in this recording.
		Repeated calls to ``execute(stream)`` preserve the recording.

	.. cpp:function:: void execute(Stream &stream)

		Build, update or reuse the executable and launch it on this stream.
		The call does not wait for completion. Executing an empty recording
		or executing in immediate mode adds no work.

	.. cpp:function:: Dep barrier(Span<const Dep> dependencies = {})

		Add a node that joins its predecessors without reading or writing
		application data. A barrier with no predecessors is independent.
		It does not implicitly gather all earlier nodes.

	.. cpp:function:: Stats stats() const noexcept

		Return a snapshot without synchronizing the device. ``node_count``
		and ``edge_count`` describe the current recording, including barriers
		and counting repeated dependencies once. Both are zero in immediate
		mode. Reading the snapshot takes time proportional to the node count.

		Each successful graph submission increments one lifetime counter.
		``instantiate_count`` includes the first launch, topology changes
		and updates that fall back to instantiation. ``update_count`` counts
		successful executable updates. ``replay_count`` counts launches
		that reuse the executable unchanged. These counters survive
		``restart()`` and exclude empty recordings and immediate mode.

	.. cpp:function:: void set_name(Dep dep, const char *name)

		Copy a label for DOT output. Only handles from this recording
		accept labels. Restarting clears labels. Renaming a node does
		not affect executable reuse.

	.. cpp:function:: bool dump_dot(const char *path) const

		Write the current recording to a Graphviz DOT file, replacing its
		contents. Return false on file errors. This works before execution.
		Node numbers follow recording order and edges point from dependencies
		to their consumers.

		.. code-block:: cpp

			graph.restart();
			auto clear = graph.memset(data.span(), 0);
			graph.set_name(clear, "Clear residuals");
			graph.barrier({ clear });
			graph.dump_dot("solver.dot");
			graph.execute(stream);
			auto stats = graph.stats();  // Two nodes, one edge.

.. cpp:class:: ns::Graph::Dep

	A copyable handle to one recorded node. Use ``ns::Graph::Dep{}`` for an
	optional predecessor. Operations in immediate mode also return this
	empty handle. Only handles from the current recording contribute
	edges. Empty handles, handles from other graphs and handles from
	earlier recordings are ignored. Obtain fresh handles after ``restart()``.

	Use ``graph.contains(dep)`` to query membership. The former public
	``ID`` and ``Index`` fields are no longer exposed.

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

.. cpp:function:: template<typename Dst, typename Src> ns::Graph::Dep ns::Graph::copy(Dst *dst, const Src *src, size_t count, Span<const Dep> dependencies = {})

	Copy ``count`` elements. The two-view overload uses the source shape.
	As with :doc:`streams`, a host span and device span must have matching
	trivially copyable elements. Keep host buffers alive at stable addresses
	across replays. Pinned storage is a good choice for repeated transfers.

	Device views may differ in element type and strides. The graph records
	a linear or pitched copy when possible. Conversion kernels apply
	``static_cast<Dst>`` to every value and require device-accessible storage
	on both sides. Include ``launch_utils.cuh`` in a CUDA source file for
	conversions, custom accessors and views with more than three dimensions.

.. cpp:function:: template<typename T> ns::Graph::Dep ns::Graph::fill(T *values, T value, size_t count, Span<const Dep> dependencies = {}, int block_size = 256)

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
	graph.execute(stream);
	stream.sync();

.. cpp:function:: ns::Graph::Dep ns::Graph::memcpy(void *dst, const void *src, size_t bytes, Span<const Dep> dependencies = {})

	Copy bytes between disjoint buffers. When both pointers have the same
	element type, cast one to ``void *`` or ``const void *`` for byte counts.

.. cpp:function:: ns::Graph::Dep ns::Graph::memcpy_2d(void *dst, size_t dst_pitch, const void *src, size_t src_pitch, size_t width, size_t height, Span<const Dep> dependencies = {})

	Specify width and pitches in bytes and height in rows.

.. cpp:function:: ns::Graph::Dep ns::Graph::memcpy_3d(void *dst, size_t dst_pitch, size_t dst_height, const void *src, size_t src_pitch, size_t src_height, size_t width, size_t height, size_t depth, Span<const Dep> dependencies = {})

	Specify width and pitches in bytes. Each buffer supplies its full
	slice height in rows. The final height and depth specify the number
	of rows and slices to copy.

.. cpp:function:: ns::Graph::Dep ns::Graph::memset(void *address, int value, size_t bytes, Span<const Dep> dependencies = {})

	Repeat the low byte of ``value`` across a device buffer. A packed
	``dev::Span``, ``dev::Span2D`` or ``dev::Span3D`` supplies the byte count.

.. cpp:function:: template<typename... Args> auto ns::Graph::launch(KernelFunc<Args...> func, Span<const Dep> dependencies, const dim3 &grid_dim, const dim3 &block_dim, unsigned int shared_mem = 0)

	Supply the kernel arguments to the returned callable to record a
	kernel node and obtain its dependency handle. Omit the dependency
	argument for a root kernel. A zero launch dimension records a barrier
	in graph mode and preserves the supplied edges.

	The callable copies its configuration and dependency list, so it can
	be saved and invoked later in the same recording. Each invocation uses
	the original predecessors. Calling it after ``restart()`` or destruction
	of the graph returns an empty handle and submits no work.

For a fork followed by a join, compute the two independent branches
first. This fragment uses the buffers and kernel from the
:doc:`replay tutorial </tutorials/graph>`.

.. code-block:: cuda

	graph.restart();
	auto x = graph.fill(a.span(), 2);
	auto y = graph.fill(b.span(), 10);
	auto ready = graph.barrier({ x, y });
	auto launch_add = graph.launch(add, { ready }, 1, count);
	auto result = launch_add(a.span(), b.cspan());
	graph.copy(host, a.cspan(), { result });
	graph.execute(stream);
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
