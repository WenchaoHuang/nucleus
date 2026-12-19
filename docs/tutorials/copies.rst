Copy and fill buffers
=====================

Copy three integers into the middle of an eight-element buffer. The exercise
uses a sentinel value to expose accidental writes and a final byte clear to
distinguish ``fill`` from ``memset``.

.. dropdown:: Complete source · copies.cu

	:download:`Download copies.cu <code/copies.cu>` or get the
	`CMake project with all eight programs <../nucleus-tutorials.zip>`_.

	.. literalinclude:: code/copies.cu
		:language: cuda
		:start-at: #include
		:tab-width: 4
		:linenos:

1. Separate storage from views
------------------------------

.. literalinclude:: code/copies.cu
	:language: cuda
	:start-at: auto device
	:end-at: ns::Array<int> buffer
	:dedent: 1

``input`` and ``result`` own host memory. ``source`` and ``buffer`` own
device memory. The allocator determines where the allocation lives.
Calling ``span()`` borrows a writable range from a mutable array.
``cspan()`` borrows it for reading. Neither call allocates or moves data.

2. Upload and initialize
------------------------

.. literalinclude:: code/copies.cu
	:language: cuda
	:start-at: stream.copy(source
	:end-at: stream.fill
	:dedent: 1

The device view determines the element type. The contiguous host array
converts to ``ns::Span<const int>`` for the upload. A ``std::vector<int>``
works too. For a partial host upload, select the range explicitly.

.. code-block:: cuda

	ns::Span<const int> selected(input);
	stream.copy(source.span(), selected.first(2));

This variation only initializes the first two device elements. If you use
it, limit the next copy to ``source.cspan().first(2)`` as well. An
unwritten third element has no defined starting value.

``fill`` launches a kernel that assigns one typed value to each element.
Use a value of the same type as the destination. For example, pass
``1.0f`` to a float span. Include ``launch_utils.cuh`` in the CUDA file.

3. Copy a short source into a long destination
----------------------------------------------

.. literalinclude:: code/copies.cu
	:language: cuda
	:start-at: stream.copy(buffer
	:end-at: stream.memset
	:dedent: 1

``buffer.subspan(2)`` starts at element 2 and has six elements available.
The three-element source sets the copy length. Only indices 2, 3 and 4
change. Index 5 retains the sentinel. The second call clears the bytes of
two integers at the end of the buffer.

.. raw:: html

	<figure hidden class="ns-demo" id="copy-demo">
		<figcaption>Device buffer after each operation</figcaption>
		<div class="ns-steps" role="group" aria-label="Choose a completed step">
			<button type="button">1. Fill</button>
			<button type="button">2. Copy</button>
			<button type="button">3. Clear</button>
		</div>
		<ol class="ns-cells" aria-label="Buffer values by index"></ol>
		<output aria-live="polite"></output>
	</figure>

.. important::

	The destination must hold the entire source. Nucleus checks this with
	``NS_ASSERT`` on the host when assertions are enabled. A release build
	with ``NDEBUG`` does not truncate an oversized copy. Shorten the **source**
	view to request a prefix. For 2D and 3D copies check each dimension.

Fill a value or repeat a byte
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

On a system with four-byte integers, ``memset(buffer.span(), 1)`` puts
``0x01`` in each byte. Each integer then holds ``0x01010101``, or 16,843,009.
``fill(buffer.span(), 1)`` stores the integer 1. For clearing ordinary
integer data, repeating a zero byte is sufficient.

4. Read back the result
-----------------------

.. literalinclude:: code/copies.cu
	:language: cuda
	:start-at: stream.copy(result
	:end-at: stream.sync();
	:dedent: 1

Keep the host buffers alive and their addresses stable through completion.
Calling ``reserve`` on a vector only changes capacity. Use ``resize`` or a
sized constructor to provide writable elements before downloading.
A host span alone cannot keep a temporary container alive.

After :ref:`configuring the tutorials <build-tutorials>`, run these commands
from the root of the Nucleus checkout.

.. code-block:: text

	cmake --build build/tutorials --config Release --target copies
	ctest --test-dir build/tutorials -C Release -R "^copies$" -V

.. code-block:: text

	-1 -1 4 8 15 -1 0 0

Choose the right overload
-------------------------

.. list-table::
	:header-rows: 1
	:widths: 57 43

	* - Call
	  - What sets the size
	* - ``stream.copy(device.span(), input)``
	  - Host source element count.
	* - ``stream.copy(result, device.cspan())``
	  - Device source element count.
	* - ``stream.copy(dst.span(), src.cspan())``
	  - Device source count or per-axis extent.
	* - ``stream.copy(dstPtr, srcPtr, count)``
	  - Explicit number of elements.
	* - ``stream.memcpy(dstVoidPtr, srcVoidPtr, bytes)``
	  - Explicit number of bytes.
	* - ``stream.memset(ptr, byte, bytes)``
	  - Explicit number of bytes.

The span overloads for host transfers are one-dimensional. To copy rows
from a padded host image use :ref:`pitched-copies`. Keep the same element
type for host transfers. Between device views, ``copy`` can also convert
each value with ``static_cast``. For example, copying an integer channel
with value 255 into a float channel produces ``255.0f``. Use a separate
kernel if you want to normalize the channel.

Try a shorter copy
------------------

Replace the device source in step 3 with ``source.cspan().last(2)``.
Which original value disappears, and what should the CPU check expect?

.. dropdown:: Check your result

	The source starts at 8 and contains two values. The output becomes
	``-1 -1 8 15 -1 -1 0 0``. Change the expected array to match and rerun
	the test. If you get a fourth copied value, inspect the source count.

See :doc:`/api/streams` for symbol transfers and the complete size conventions.
