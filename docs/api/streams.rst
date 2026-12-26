Streams and events
==================

See :header:`stream.h`, :header:`launch_utils.cuh`, :header:`event.h`
and :header:`scoped_timer.h`. Submit work on the same stream to preserve
queue order. Use :ref:`event-reference` to carry dependencies between
streams.

Create and synchronize
----------------------

.. cpp:class:: ns::Stream

	An execution queue associated with a device. Construct one for a
	separate non-blocking CUDA stream or borrow the device's default
	stream. Most submission methods return the same ``Stream &``, so
	you can chain them. ``sync()`` ends a chain.

	.. cpp:function:: explicit Stream(Device *device, int priority = 0)

		Create an independent stream. ``device()`` returns the associated
		device, ``priority()`` the requested priority and ``handle()``
		the borrowed native handle.

	.. cpp:function:: void sync() const

		Wait on the calling CPU thread for the stream's preceding work.
		Check for CUDA errors here as well as at submission.

	.. cpp:function:: bool is_idle() const

		Query whether previously submitted work has completed. A false
		result is a snapshot. Prefer an event to order future work.

	.. cpp:function:: void set_force_sync(bool enable)

		Enable extra synchronization after operations such as copies
		and kernels for debugging. Disable it before timing.

Launch a kernel
---------------

.. cpp:function:: template<typename... Args> auto ns::Stream::launch(KernelFunc<Args...> func, const dim3 &grid_dim, const dim3 &block_dim, size_t shared_mem = 0)

	The first call configures the launch. Invoke the returned callable
	with the kernel arguments to enqueue it. ``shared_mem`` is the
	dynamic shared memory in bytes per block.

.. code-block:: cuda

	const auto blocks = ns::ceil_div(values.size(), 256);
	stream.launch(affine, blocks, 256)(values.span(), 2, 1);

See :doc:`/tutorials/first-kernel` for ``affine``. If any grid or block
dimension is zero, the launch helper skips submission. ``CUDA_for(i, n)``
is an alias for the one-dimensional ``NS_BOUNDS_CHECK`` guard. Use
explicit x, y and z coordinates for a multidimensional launch.

Copy elements
-------------

.. cpp:function:: template<typename Dst, typename Src> Stream &ns::Stream::copy(Dst *dst, const Src *src, size_t count)

	Copy ``count`` elements. The destination comes first and the regions
	must be disjoint. Use a view to supply the count or shape automatically.

.. code-block:: cuda

	std::vector<int> host(16, 7);
	ns::Array<int> a(device->default_allocator(), 16);
	ns::Array<int> b(device->default_allocator(), 32);

	stream.copy(a.span(), host);
	stream.copy(b.subspan(8), a.cspan());
	stream.copy(host, b.csubspan(8, 16)).sync();

The middle copy writes indices 8 through 23. The readback deliberately
selects the initialized part of ``b``.

* A one-dimensional copy transfers ``src.size()`` elements. A host
  ``ns::Span`` can be paired with a ``dev::Span`` in either direction.
  Use matching trivially copyable element types. The host can also
  supply a compatible contiguous vector or array.
* Two device spans can have different static or dynamic extents.
  The destination must have room for the whole source.
* ``dev::Span2D``, ``dev::Span3D`` and ``dev::MDSpan`` views of equal
  rank copy the source region to the destination origin. Every destination
  dimension must cover the corresponding source dimension.

The checks are host assertions. No overload clamps a copy to the smaller
size. A 2 × 6 destination cannot hold a 3 × 4 source rectangle even though
their element counts are equal. See :doc:`/tutorials/copies`.

Device views can have different element types. For example, copy a
3 × 2 tile of integers into a larger floating-point grid.

.. code-block:: cuda

	ns::Array2D<int> src(device->default_allocator(), 6, 4);
	ns::Array2D<float> dst(device->default_allocator(), 8, 5);
	stream.fill(src.span(), 7).fill(dst.span(), -1.0f);
	stream.copy(dst.subspan(2, 1), src.csubspan<3, 2>(1, 1));
	stream.sync();

Both views retain their own strides. Only the six selected destination
elements become ``7.0f``. A conversion uses ``static_cast<Dst>`` on each
element. Both buffers must be accessible to the stream's device, including
when passing raw pointers. For host data, upload to a matching device
buffer before converting or convert on the device before downloading.

Ordinary C++ callers can copy matching trivially copyable types through
pointers, spans and strided views of rank up to three with the default
accessor. Nucleus uses a linear or pitched transfer when possible and
a device kernel for other strides. For type conversions, custom accessors
or higher ranks, include ``<nucleus/launch_utils.cuh>`` in a CUDA source file.

Copy bytes and pitched storage
------------------------------

.. cpp:function:: Stream &ns::Stream::memcpy(void *dst, const void *src, size_t bytes)

	Transfer exactly ``bytes`` bytes without converting elements.

.. cpp:function:: Stream &ns::Stream::memcpy_2d(void *dst, size_t dst_pitch, const void *src, size_t src_pitch, size_t width, size_t height)

	Specify both pitches and the width in bytes, and the height in rows.

.. cpp:function:: Stream &ns::Stream::memcpy_3d(void *dst, size_t dst_pitch, size_t dst_height, const void *src, size_t src_pitch, size_t src_height, size_t width, size_t height, size_t depth)

	Specify width and both pitches in bytes. Each buffer supplies the
	height of a full slice in rows. The final height and depth specify
	the rows and slices to copy. The slice spacing is ``pitch * slice_height``.

.. important::

	Migrate calls that used typed pointers and element counts to ``copy``.
	The old matching pointer signatures are deleted to catch unit mistakes.
	For a byte transfer between matching typed pointers, cast one endpoint
	to ``void *`` or ``const void *`` and supply a byte count or byte width.

For example, number a packed 5 × 4 × 3 volume in linear order, then
download the 2 × 2 × 2 box whose origin is ``(1, 1, 1)``. The first
element is at offset ``1 * 20 + 1 * 5 + 1 = 26``. The destination contains
two rows per slice. Include ``<numeric>`` for ``std::iota``.

.. code-block:: cuda

	ns::Array3D<int> volume(device->default_allocator(), 5, 4, 3);
	std::vector<int> source(volume.size());
	std::iota(source.begin(), source.end(), 0);
	stream.copy(volume.data(), source.data(), source.size());
	std::array<int, 8> box{};
	const auto slice = volume.width() * volume.height();
	const auto origin = slice + volume.width() + 1;
	stream.memcpy_3d(static_cast<void*>(box.data()), 2 * sizeof(int), 2,
	                 volume.data() + origin, volume.pitch(), volume.height(),
	                 2 * sizeof(int), 2, 2).sync();

The box contains ``26 27 31 32`` in its first slice and ``46 47 51 52``
in its second. The difference of 20 between corresponding elements
comes from the four rows of five elements in the full source slice.

An image endpoint replaces the corresponding linear pointer and pitch
arguments with an ``ImagePtr``. Width then counts pixels, including for
runtime-format images. See :doc:`images` for the four copy directions.

Fill elements or set bytes
--------------------------

.. cpp:function:: template<typename T> Stream &ns::Stream::fill(T *values, T value, size_t count, int block_size = 256)

	Assign a typed value to every element using a kernel. Include
	``launch_utils.cuh`` and use a value matching the element type.

.. cpp:function:: Stream &ns::Stream::memset(void *address, int value, size_t bytes)

	Repeat a byte across the specified byte count.

Both functions also accept a packed ``Span``, ``Span2D`` or ``Span3D``
device view. ``fill`` also accepts a strided ``MDSpan``, including a
rectangle or box returned by ``subspan``, and leaves the padding untouched.
The view supplies the size. On a span, the optional third
argument to ``fill`` is the **block size**. To fill a prefix, pass a
shorter view. For a device array of 16 floats, these two calls set the
first half to ``1.0f`` and the second half to zero.

.. code-block:: cuda

	stream.fill(values.span().first(8), 1.0f);
	stream.memset(values.span().last(8), 0);

Copy a CUDA symbol
------------------

Include :header:`launch_utils.cuh` in the CUDA translation unit that calls
``memcpy_to_symbol`` or ``memcpy_from_symbol``. Pass the array symbol by name
or a scalar symbol by address. For a pointer returned by
``Device::get_symbol_address``, use ``Stream::copy`` with matching trivially
copyable element types.

For typed symbols, offset and count are in elements. The overload without
an offset starts at zero. This example writes and reads slots 2 and 3.

.. code-block:: cuda

	__constant__ int coefficients[8];

	void update(ns::Stream & stream)
	{
		const int input[]{ 4, 9 };
		int output[2]{};
		stream.memcpy_to_symbol(coefficients, 2, input, 2);
		stream.memcpy_from_symbol(output, coefficients, 2, 2).sync();
	}

The ``void`` overloads interpret offsets and counts in bytes. Keep the
host arrays alive through completion, including on the upload path.

.. _event-reference:

Events and timing
-----------------

.. cpp:class:: ns::EventRef

	A non-owning event handle. Use ``is_done()`` to poll, ``sync()``
	to wait on the host and ``handle()`` for borrowed CUDA interoperation.

.. cpp:class:: ns::Event

	Create with ``Event(device, blocking_sync)``. The default is
	``false``. A synchronization event has timing disabled. It owns its
	handle and can be moved. ``release()`` transfers ownership of the raw
	handle to the caller.

.. cpp:function:: Stream &ns::Stream::record(EventRef event)

	Record a marker after earlier operations in this queue.

.. cpp:function:: Stream &ns::Stream::wait_for(EventRef event)

	Make subsequent work wait for the recorded marker. The host can
	continue issuing commands.

.. cpp:class:: ns::TimedEvent

	Record two timed events and wait for completion. Subtract the start
	from the end to get a ``std::chrono::nanoseconds`` duration.
	See :doc:`/tutorials/events` for placement around a kernel.

.. cpp:class:: ns::ScopedTimer

	Record the start on construction and synchronize on destruction.
	Retrieve ``get_future()`` once, then wait on the future outside the
	timer scope. The referenced stream must outlive the timer.
	See :ref:`measure-kernels`.

Submit a host function or graph
-------------------------------

``launch_host_func(callback, user_data)`` enqueues a function with
signature ``void callback(T *)``. Keep the pointed-to object alive
through the callback. Do not call CUDA APIs from it or wait for later
work on the same queue. See NVIDIA's `host function rules
<https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__EXECUTION.html>`_.

``launch_graph(exec)`` accepts a native ``cudaGraphExec_t``. For a
Nucleus :doc:`graph <graphs>`, call ``graph.execute(stream)``.
