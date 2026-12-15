Examples
========

The repository ships nine example programs in addition to the eight
:doc:`tutorials </tutorials/index>`. The examples focus on specific
library features and benchmarks. Build them as part of Nucleus itself.

Build a first example
---------------------

Run the following commands after configuring the library in
:doc:`installation`. The examples are disabled by default.

.. code-block:: text

	cmake -S . -B build/library -DNUCLEUS_BUILD_EXAMPLES=ON
	cmake --build build/library --config Release --target default_allocator

.. tab-set::

	.. tab-item:: Linux
		:sync: linux

		.. code-block:: bash

			./build/library/examples/default_allocator/default_allocator

	.. tab-item:: Windows
		:sync: windows

		For a Visual Studio shared build the executable is placed beside
		the DLL. Some console programs wait for a key press before exiting.

		.. code-block:: powershell

			.\build\library\Release\default_allocator.exe

The expected final message is ``Processed 1024 values using the runtime
default allocator.`` Change the target name to build a different example,
or omit ``--target default_allocator`` to build them all.

Allocation and data movement
----------------------------

:example:`default_allocator`
	Two kernels initialize and transform data using the runtime default
	allocator. Trace the scratch offset span from creation through the
	second kernel. Compare the explicit allocation in
	:doc:`/tutorials/first-kernel`.

:example:`customized_allocator`
	A derived device allocator tracks allocations and deallocations while
	a sequence of arrays replaces the previous contents. The outstanding
	total should return to zero. Compare the peak with the final count.

:example:`scratch_arena`
	The first pass processes 1,024 values and the second processes 512.
	The program prints the arena capacity before and after the smaller
	workload. Both are 8,192 bytes for its float and 32-bit index buffers.
	See :doc:`/tutorials/scratch` for a smaller exercise.

:example:`pinned_memory`
	Compares pageable and pinned memory transfers with ``ScopedTimer``.
	The largest buffer contains 128 × 1,024 × 1,024 integers. Allow
	512 MiB each for the pageable host vector, the pinned host array
	and the device array with four-byte integers. Read the timing scope
	before comparing the reported values.

:example:`random_access`
	Compares sequential and shuffled access patterns with three- and
	four-component floating-point elements. The working set grows between
	trials. Inspect the index order and the allocation sizes before drawing
	conclusions about layout.

.. note::

	The folder is ``random_access``. The CMake target and executable are
	currently spelled ``ramdom_access``. Use this spelling when building.

	.. code-block:: text

		cmake --build build/library --config Release --target ramdom_access

Images and rendering
--------------------

:example:`customized_pixel_type`
	Maps custom C++ pixel structs to Nucleus formats, writes through
	surfaces and transfers the images to host arrays. Check how each
	struct's layout matches its declared format before adapting it.

:example:`julia_set`
	Animates a Julia set by varying a parameter each frame. Compare the
	one-dimensional launch and window update with the two-dimensional
	:doc:`headless renderer </tutorials/julia>`.

:example:`dynamic_texture`
	Updates an image through a surface, then samples it in a separate
	rendering kernel on the same stream. Follow the conversion from an
	unsigned-byte image to a floating-point texture view.

:example:`multi_gpu`
	Uses separate devices, allocations and streams. It requires at least
	two visible CUDA GPUs. Review :doc:`devices` before extending it.

The windowed ``julia_set``, ``dynamic_texture`` and ``multi_gpu`` targets
are enabled only by the MSVC build. The other six targets are included
in both the Linux and Windows example builds.

Find a focused test
-------------------

When you need to check edge cases, start with a test that exercises
the operation in isolation.

* :source:`tests/test_stream.cu` covers transfer paths and stream operations.
* :source:`tests/test_dev_mdspan.cu` checks shape conversion, mappings and strides.
* :source:`tests/test_graph.cu` checks parameter changes, dependencies and replay.
* :source:`tests/test_memory_pool.cpp` exercises stream-ordered allocations.
* :source:`tests/test_texture.cu` and :source:`tests/test_surface.cu` exercise image access.

Enable ``NUCLEUS_BUILD_TESTS`` to build the suite and follow the
:doc:`test commands <installation>`. The project registers a single
``nucleus-tests`` test with CTest. The tutorial project registers each
program separately.
