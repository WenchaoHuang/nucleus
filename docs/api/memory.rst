Allocators and pools
====================

See :header:`allocator.h`, :header:`memory_pool.h` and
:header:`scratch_arena.h`. For a cross-stream release example see
:doc:`/guide/allocators`.

Allocator interface
-------------------

.. cpp:class:: ns::Allocator

	The base interface for linear allocations. Supply a shared allocator
	to an array or scratch arena to keep the allocator alive with its storage.

	.. cpp:function:: void *allocate_memory(size_t bytes)

		Allocate a number of **bytes**. A request for zero returns null.

	.. cpp:function:: void deallocate_memory(void *ptr)

		Return an allocation to the allocator that created it. A null
		pointer is ignored.

Implement ``do_allocate_memory`` and ``do_deallocate_memory`` in a
derived allocator. See :example:`customized_allocator` for an accounting
example. Keep the public wrappers as the caller's entry points.

.. cpp:class:: ns::HostAllocator

	Use CUDA page-locked host memory. The CPU can read and write the
	allocated elements. A pending GPU transfer still has a lifetime and
	requires synchronization before conflicting CPU access.

.. cpp:class:: ns::DeviceAllocator

	Bound to a specific ``Device *``. ``device()`` returns that device.
	``allocation_stream()`` returns the queue that orders linear allocation
	and deallocation, or null when the allocation is immediately available.

	Images and mipmapped images use the texture allocation interface.
	An override of the linear allocation hooks alone does not change how
	those image resources are allocated.

The aliases ``AllocPtr``, ``HostAllocPtr`` and ``DevAllocPtr`` name
shared pointers to these allocator types. The allocator is shared even
when the array itself is move-only.

MemoryPool
----------

.. cpp:class:: ns::MemoryPool

	Create a device-specific CUDA memory pool. Pool allocation is for
	linear storage. It does not replace the default allocator on the
	device or in the runtime.

	.. cpp:function:: static bool is_supported(const Device *device) noexcept

		Query the device's CUDA memory pool capability before construction.

	.. cpp:function:: explicit MemoryPool(Device *device)

		Create a pool associated with the given device.

	.. cpp:function:: DevAllocPtr create_allocator(std::shared_ptr<Stream> stream) const

		Create an allocator that enqueues allocation and release on this
		stream. Use a stream on the pool's device. The allocator retains
		the pool handle and the stream.

	.. cpp:function:: void set_release_threshold(uint64_t bytes)

		Set the pool's retention threshold. Inspect ``release_threshold()``
		for the current policy. Live allocations can exceed this threshold.

	.. cpp:function:: uint64_t used_bytes() const

		Bytes in use by active pool allocations.

	.. cpp:function:: uint64_t reserved_bytes() const

		Total bytes held by the pool. This can include unused capacity.

	.. cpp:function:: void trim_to(size_t bytes = 0)

		Request release of unused memory down toward the specified byte
		count. Complete relevant frees before checking the effect.

Keep the allocator's stream alive through every use. For a different
consumer stream, use an event after allocation and a dependency back
to the allocator stream after the last consumer. See
:doc:`/tutorials/events` for event mechanics.

ScratchArena
------------

.. cpp:class:: ns::ScratchArena

	A reusable backing allocation plus a byte offset. Supply an allocator,
	an initial capacity in bytes, both or neither. The default allocator
	is the runtime's current device allocator.

	.. cpp:function:: void reserve(size_t capacity)

		Grow when the request exceeds existing capacity. Growth discards
		previous temporaries and rewinds the offset. Smaller requests
		leave the current offset unchanged.

	.. cpp:function:: dev::Span<byte> allocate_bytes(size_t bytes, size_t alignment = 1)

		Allocate a byte span at the requested alignment. A zero-length
		allocation consumes no space, including padding.

	.. cpp:function:: template<typename T> dev::Span<T> allocate(size_t count, size_t alignment = alignof(T))

		Align the next address to the greater of ``alignof(T)`` and
		``alignment``. Use a mutable, non-volatile element type. Reserve
		enough bytes including padding before allocating.

	.. cpp:function:: template<typename T> dev::Span2D<T> allocate_2d(uint32_t width, uint32_t height, size_t alignment = alignof(T))

		Align the first element of a packed rectangle. Rows have no padding.

	.. cpp:function:: template<typename T> dev::Span3D<T> allocate_3d(uint32_t width, uint32_t height, uint32_t depth, size_t alignment = alignof(T))

		Align the first element of a packed volume. Rows and slices have no padding.

	.. cpp:function:: void reuse() noexcept

		Reset the offset. Previously issued views can now overlap new
		allocations. No bytes are zeroed.

	.. cpp:function:: void clear() noexcept

		Release the backing allocation and reset the offset.

Specify alignments in bytes as positive powers of two. ``capacity()``,
``used()`` and ``remaining()`` report bytes. ``used()`` includes padding
before the first allocation and between regions. ``empty()``
reports whether the arena has a backing allocation. A reserved arena
can have zero used bytes while still owning memory. Use
``ns::aligned_end_offset<T>(offset, count, alignment)`` from :header:`utility.h`
to :ref:`plan the regions <plan-scratch>`. The alignment defaults to
``alignof(T)``. See :doc:`/tutorials/scratch`.
