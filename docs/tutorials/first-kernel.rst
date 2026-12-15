Your first kernel
=================

Transform the integers 0 through 1,002 into the odd numbers 1 through 2,005.
You will allocate one device buffer, launch four blocks and check every result
on the CPU. The length leaves a partial block so you can see why a bounds
check matters.

First, :ref:`configure the tutorial project <build-tutorials>`. The complete
file is available below. Each step uses a section of that same file.

.. dropdown:: Complete source · first_kernel.cu

	:download:`Download first_kernel.cu <code/first_kernel.cu>` or get the
	`CMake project with all eight programs <../nucleus-tutorials.zip>`_.

	.. literalinclude:: code/first_kernel.cu
		:language: cuda
		:start-at: #include
		:tab-width: 4
		:linenos:

1. Include the CUDA definitions
-------------------------------

.. literalinclude:: code/first_kernel.cu
	:language: cuda
	:start-at: #include
	:end-at: #include <vector>

Compile this file as CUDA C++20. The public headers declare the owners,
device and stream. ``launch_utils.cuh`` provides the kernel launch templates,
``CUDA_for`` and the CUDA runtime definitions. Include it in the ``.cu``
translation unit that submits the work.

2. Write the kernel
-------------------

.. literalinclude:: code/first_kernel.cu
	:language: cuda
	:start-at: __global__
	:end-before: int main
	:tab-width: 4

``dev::Span<int>`` carries a device pointer and an element count. Passing
the span by value gives each thread a view of the same allocation. Writing
``values[i]`` changes the element in that allocation.

``CUDA_for(i, values.size())`` declares one index and returns from the
kernel for threads outside the range. It expands to the equivalent of the
two statements below. Each surviving thread processes **one** element.

.. code-block:: cuda

	const auto i = blockDim.x * blockIdx.x + threadIdx.x;
	if (i >= values.size()) return;

Use a one-dimensional grid with this macro. For a grid with both x and y
coordinates, compute both indices as in :doc:`strides`. In a kernel with
block-wide synchronization, keep participating threads on the path to
the barrier and guard individual memory operations.

3. Choose the owner and the stream
----------------------------------

.. literalinclude:: code/first_kernel.cu
	:language: cuda
	:start-at: auto device
	:end-at: ns::Array<int> values
	:dedent: 1

This example assumes a visible GPU at index 0. ``Runtime`` owns the device
and the device owns its default stream. Borrow that stream by reference.
The local ``ns::Array<int>`` owns the allocation made by the same device's
allocator. Its initial contents are unspecified.

``std::iota`` sets up a predictable host input. The vector stays allocated
until the readback finishes, so its address remains valid for both copies.
The GPU allocation is separate from the host vector. A span describes one
allocation and does not transfer data between the two.

4. Cover the last partial block
-------------------------------

.. literalinclude:: code/first_kernel.cu
	:language: cuda
	:start-at: constexpr int block_size
	:end-at: const auto blocks
	:dedent: 1

Divide 1,003 by 256 and round up. Four blocks create 1,024 threads.
The last block starts at 768, writes indices 768 through 1,002 and returns
early for the remaining 21 threads. Integer division rounded down would
leave 235 elements unchanged.

5. Submit the work
------------------

.. literalinclude:: code/first_kernel.cu
	:language: cuda
	:start-at: stream.memcpy(values
	:end-at: stream.sync();
	:dedent: 1
	:emphasize-lines: 2

The first argument of ``memcpy`` is always the destination. The upload
uses a writable device span and the readback uses a const device span.
The host vector converts to an appropriate host view in each call.

Read the launch as two calls.

#. ``launch(affine, blocks, block_size)`` selects the function and launch
   dimensions. The result is a callable.
#. ``(values.span(), 2, 1)`` supplies the arguments and queues the kernel.
   The returned ``Stream &`` can accept another operation.

The upload, kernel and download share a queue. Calling ``sync()`` once at
the end is enough for the CPU to read the result. Avoid reallocating,
writing to or destroying either buffer while a queued operation uses it.

6. Run and check every value
----------------------------

.. code-block:: text

	cmake --build build/tutorials --config Release --target first_kernel
	ctest --test-dir build/tutorials -C Release -R "^first_kernel$" -V

After the runtime logs, find the following line.

.. code-block:: text

	Checked 1003 values, first = 1, last = 2005

The program checks each element and exits with status 1 on the first
mismatch. A correct first value alone would miss an undersized grid.
If the last value is still 1,002, inspect the block count first. If the
kernel never runs, make sure the launch has its second pair of parentheses.

Try a different transform
-------------------------

Change the kernel arguments to ``3, -2``. Update the CPU check to
``3 * i - 2``, rebuild and predict both end values before running.

.. dropdown:: Check your prediction

	The first result is −2. The last index is 1,002, so the final result is
	3,004. The grid still needs four blocks because the element count did
	not change.

Next, :doc:`copies` shows how to keep part of an allocation untouched when
the source and destination sizes differ.
