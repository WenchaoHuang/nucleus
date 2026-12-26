Choose an allocator
===================

Start with the device allocator for long-lived arrays. Introduce a
different allocator when an actual lifetime or transfer requirement
calls for it. The owner of the bytes and the queue using them must still
agree on when the bytes can be reused.

Match storage to the operation
------------------------------

.. list-table::
	:header-rows: 1
	:widths: 36 32 32

	* - Need
	  - Use
	  - Lifetime boundary
	* - A persistent device buffer
	  - ``device->default_allocator()``
	  - Last queued operation on the buffer.
	* - Host staging for a transfer
	  - ``ns::HostAllocator``
	  - Transfer completion and the host's last read.
	* - Several temporary regions per pass
	  - ``ns::ScratchArena``
	  - Next reuse of the same bytes.
	* - Frequent allocations on a known queue
	  - ``ns::MemoryPool::create_allocator``
	  - Stream-ordered allocation and release.
	* - Allocation accounting
	  - A derived allocator
	  - Matching allocate and deallocate calls.

Stage transfers in pinned memory
--------------------------------

A host vector is convenient for ordinary uploads. When the application
depends on overlapping transfers with other work, use page-locked staging
buffers and measure the result. CUDA can stage pageable memory through
pinned storage, which can make an asynchronous copy block the caller.
See the `CUDA synchronization rules
<https://docs.nvidia.com/cuda/cuda-runtime-api/api-sync-behavior.html>`_.

.. code-block:: cpp

	auto device = ns::Runtime::device(0);
	auto & stream = device->default_stream();
	auto host_allocator = std::make_shared<ns::HostAllocator>();
	ns::Array<int> staging(host_allocator, 1024);
	ns::Array<int> values(device->default_allocator(), staging.size());

	ns::Span<int> host(staging.data(), staging.size());
	std::iota(host.begin(), host.end(), 0);
	stream.copy(values.span(), host);
	stream.copy(host, values.cspan()).sync();

The host view makes the staging buffer's role explicit. Include
``<nucleus/allocator.h>`` for the complete allocator type and
``<numeric>`` for ``std::iota``. The upload and download are ordered
on one stream. Keep the buffer alive and avoid concurrent CPU access
until the transfer finishes.

Reuse a small number of staging buffers. For double buffering, associate
a completion event with each slot and wait on it before the CPU writes
that slot again. The :example:`pinned_memory` example compares pageable
and pinned transfers over a range of sizes.

.. _plan-scratch:

Plan a scratch arena
--------------------

For several temporaries, add their sizes **in allocation order**.
``aligned_end_offset<T>`` rounds the current offset for the next element
type and adds the requested bytes. Start with an adequately aligned base.

.. code-block:: cpp

	size_t bytes = 0;
	bytes = ns::aligned_end_offset<unsigned char>(bytes, 3);
	bytes = ns::aligned_end_offset<float>(bytes, 8);

	ns::ScratchArena scratch(device->default_allocator(), bytes);
	auto flags = scratch.allocate<unsigned char>(3);
	auto scores = scratch.allocate<float>(8);

With four-byte float alignment the three flags use bytes 0–2, byte 3
is padding and eight scores occupy bytes 4–35. The required capacity is
36 bytes. Call ``reuse()`` only once the next use of the bytes is
ordered after the previous use. See :doc:`/tutorials/scratch` for a
complete three-pass program.

For a stricter alignment, pass the same byte alignment when planning
and allocating each region. If the allocator does not guarantee the
largest alignment in the layout, add up to that alignment minus one
byte to the planned capacity to cover the initial address offset.

.. code-block:: cpp

	size_t bytes = ns::aligned_end_offset<ns::byte>(0, 17, 128);
	bytes = ns::aligned_end_offset<float>(bytes, 8, 512);

	ns::ScratchArena scratch(device->default_allocator());
	scratch.reserve(bytes + 511);
	auto temp = scratch.allocate_bytes(17, 128);
	auto scores = scratch.allocate<float>(8, 512);

With a 512-byte aligned base, the 17-byte region starts at offset 0
and the scores occupy bytes 512–543. In that case ``scratch.reserve(bytes)``
is sufficient. The arena aligns each allocation using its actual address.

Return pooled storage on the right stream
-----------------------------------------

A pool allocator records allocation and release on the stream passed to
``create_allocator``. When a second stream uses the buffer you need an edge
in **each direction**. Check ``ns::MemoryPool::is_supported(device)`` before
selecting this path. The example below assumes support and a CUDA translation
unit with the event, memory pool and launch headers included.

.. code-block:: cuda

	auto owner = std::make_shared<ns::Stream>(device);
	ns::Stream worker(device);
	ns::MemoryPool pool(device);
	auto allocator = pool.create_allocator(owner);
	ns::Event ready(device), finished(device);

	{
		ns::Array<float> data(allocator, 256);
		owner->record(ready);
		worker.wait_for(ready).fill(data.span(), 1.0f).record(finished);
		owner->wait_for(finished);
	}
	owner->sync();

#. The allocation enters the owner's queue before ``ready`` is recorded.
#. The worker waits for the allocation, writes the buffer and records
   ``finished`` after its last use.
#. The owner waits for ``finished``. Leaving the inner scope enqueues
   release on the owner stream behind that wait.
#. Synchronizing the owner covers both the worker dependency and the
   release. The pool may keep reserved bytes for future requests.

With a single queue the stream already orders these operations. When
comparing pool statistics, observe ``used_bytes()`` and ``reserved_bytes()``
after the relevant work completes. See :doc:`/api/memory` for trimming.

Supply your own allocator
-------------------------

For memory accounting, derive from ``ns::DeviceAllocator`` and override
``do_allocate_memory(size_t)`` and ``do_deallocate_memory(void *)``.
Delegate to the base implementation to retain device selection and CUDA
allocation behavior. Record a size only after allocation succeeds and
remove its record when the matching deallocation occurs.

Build :example:`customized_allocator` and follow ``MyAllocator`` as arrays
of different lengths replace one another. A larger replacement can exist
briefly alongside the previous allocation. Inspect the final outstanding
byte total as well as the peak.

Prefer passing the allocator directly to the owning object when only a
subsystem needs it. ``Runtime::set_default_allocator`` changes what future
default constructions use throughout the process. Existing arrays keep
their original allocator. See :doc:`devices` before changing the default
in a program that uses multiple GPUs.
