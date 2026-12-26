Reuse temporary storage
=======================

Suppose each pass needs eight integer keys and a 4 × 2 float grid. After
the host checks the results, the next pass can overwrite both. Reserve a
single allocation, divide it into typed views and reuse it three times.
The test checks the data as well as reporting the bytes used.

.. dropdown:: Complete source · scratch.cu

	:download:`Download scratch.cu <code/scratch.cu>` or get the
	`CMake project with all eight programs <../nucleus-tutorials.zip>`_.

	.. literalinclude:: code/scratch.cu
		:language: cuda
		:start-at: #include
		:tab-width: 4
		:linenos:

1. Choose the backing allocator
-------------------------------

.. literalinclude:: code/scratch.cu
	:language: cuda
	:start-at: auto device
	:end-before: constexpr size_t count
	:dedent: 1

The default allocator works for this example. When the GPU supports CUDA
memory pools, the program creates a pool allocator bound to the same
stream it uses for the computation. That allocator retains both the pool
handle and the shared stream. Leaving the local ``if`` scope is safe.

The pool controls how the backing allocation is acquired and released.
The arena controls which part of that allocation is available for
each temporary view. You can use either facility independently.

2. Reserve enough bytes up front
--------------------------------

.. literalinclude:: code/scratch.cu
	:language: cuda
	:start-at: constexpr size_t count
	:end-at: ns::ScratchArena arena
	:dedent: 1

Here both types have four-byte alignment and each region is 32 bytes long.

.. list-table::
	:header-rows: 1

	* - Byte range
	  - View
	  - Contents
	* - 0–31
	  - ``dev::Span<int>``
	  - Eight keys.
	* - 32–63
	  - ``dev::Span2D<float>``
	  - Two rows of four scores.

The arena aligns the start of each region for its element type. If the
first allocation were three bytes and the next were a four-byte float,
one extra byte would be needed before the float on a four-byte aligned
base. A conservative budget adds up to ``alignof(T) - 1`` padding bytes
for each allocation. For stricter alignment, see
:ref:`planning an aligned arena <plan-scratch>`.

.. warning::

	``allocate`` advances an offset into existing storage. It does not grow
	the arena. Calculate capacity before taking views. Growing the arena
	with ``reserve`` replaces the backing buffer and invalidates existing views.

3. Partition and reuse the arena
--------------------------------

.. literalinclude:: code/scratch.cu
	:language: cuda
	:start-at: arena.reuse();
	:end-at: stream->sync();
	:dedent: 2

Each iteration rewinds the allocation offset with ``reuse()``. The two
allocations then occupy the same byte ranges as the previous pass.
Both are written before they are read. Contents from an earlier pass
are never part of the contract.

The integer view is one-dimensional, so it can copy directly into the
host array. The score grid is packed and the host wants every element
in row-major order, so the example copies eight floats from its base
pointer. There is one wait before CPU verification.

A GPU-only loop can rely on a single stream's ordering when reusing the
same storage. Between streams, all earlier users must finish before an
overlapping write. Use :doc:`events` to express those dependencies.

4. Distinguish reuse from release
---------------------------------

.. literalinclude:: code/scratch.cu
	:language: cuda
	:start-at: arena.clear();
	:end-at: stream->sync();
	:dedent: 1

``reuse()`` retains capacity. ``clear()`` releases the backing allocation
and resets the offset. With a pool-backed allocator, deallocation is
queued on the allocator's stream. The final synchronization waits for
that release. The pool can still retain unused memory for subsequent
allocations.

5. Check all three passes
-------------------------

After :ref:`configuring the tutorials <build-tutorials>`, run these commands
from the root of the Nucleus checkout.

.. code-block:: text

	cmake --build build/tutorials --config Release --target scratch
	ctest --test-dir build/tutorials -C Release -R "^scratch$" -V

.. code-block:: text

	Pass 1 used 64 of 64 bytes
	Pass 2 used 64 of 64 bytes
	Pass 3 used 64 of 64 bytes

Each score in pass 3 must be 1.5 and each key must be 3. If the used
byte count grows between passes, check where you call ``reuse()`` before
running again.

Try changing the shape
----------------------

Change ``allocate_2d<float>(4, 2)`` to ``allocate_2d<float>(2, 4)``.
Predict the used bytes and the new row pitch.

.. dropdown:: Check your calculation

	The shape still holds eight floats. Usage stays at 64 total bytes.
	Each row is now two floats wide, so its pitch becomes eight bytes.

Continue to :doc:`/guide/allocators` for pinned buffers and ownership
across streams, or see :doc:`/api/memory` for pool metrics.
