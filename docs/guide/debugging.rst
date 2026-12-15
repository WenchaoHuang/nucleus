Debug and measure
=================

Start with one input, one stream and a CPU result you can compute by hand.
Add dependencies, pooling or repeated submission after that small case is
correct. This guide follows the order in which errors typically surface.

Fix the build or loader first
-----------------------------

.. list-table::
	:header-rows: 1
	:widths: 38 62

	* - Symptom
	  - First check
	* - CUDA compiler detection fails
	  - Run ``nvcc --version``, check the toolkit and host compiler pairing, then configure in an empty build directory. On Visual Studio select the installed CUDA toolset and x64 platform.
	* - Missing ``NucleusConfig.cmake``
	  - Run the install step. Point ``CMAKE_PREFIX_PATH`` to the prefix or ``Nucleus_DIR`` to the directory containing the config file.
	* - Missing ``nucleus_export.h`` or ``nucleus_version.h``
	  - Link ``Nucleus::nucleus``. A raw include path to the source tree misses generated headers.
	* - ``launch`` has an undeduced return type, or ``fill`` does not link
	  - Check that the call is compiled in a ``.cu`` file with ``<nucleus/launch_utils.cuh>`` and CUDA C++20 enabled.
	* - Cannot load ``nucleus.dll``
	  - Add the install ``bin`` directory to the current PowerShell session's ``PATH``. Also check the CUDA runtime DLL and x64 architecture.
	* - No kernel image is available
	  - Compare the device's compute capability with the architectures compiled into both the library and the application. Rebuild the affected targets.

See :doc:`installation` for complete commands. Keep library and application
build directories separate so a change of toolset is easy to spot.

Isolate the failing operation
-----------------------------

Many CUDA failures cross the Nucleus boundary as ``ns::ErrorCode``, an
integer alias. Catch it around **both** submission and completion. For
example, with a valid stream and allocated ``values`` in a CUDA file, use
the following diagnostic scope.

.. code-block:: cuda

	try
	{
		stream.fill(values.span(), 0);
		stream.sync();
	}
	catch (ns::ErrorCode error)
	{
		std::cerr << ns::Runtime::get_error_name(error) << " — "
		          << ns::Runtime::get_error_string(error) << '\n';
		throw;
	}

An error reported by a wait can originate in an earlier kernel. Add
a temporary synchronization after the suspected operation, move it
until you identify the first failure, then remove the extra waits.

For a longer sequence, use ``stream.set_force_sync(true)`` during
diagnosis. It introduces a wait after supported operations including
kernel launches and copies. Restore ``false`` before profiling. Extra
waits can hide a missing cross-stream dependency.

``Runtime::get_last_error()`` retrieves and clears CUDA's last error for
the calling thread. It cannot tell you that outstanding work completed.
Use an event or a stream wait to establish completion.

Trace wrong values
------------------

#. **Check units.** Typed counts and widths are in elements. Linear row
   pitches are bytes. MDSpan strides are elements. A 3D slice height is
   the number of rows between slices, including padding.
#. **Check the ranges.** A span copy uses the entire source. Shrink the
   source with ``first`` or ``subspan`` to limit it. A destination that is
   too small violates the contract even with assertions disabled.
#. **Check the grid.** Try a size that is one larger than your block
   size. A missing final value often points to integer division rounded
   down or a bounds check using the wrong axis.
#. **Check the lifetime.** Inspect every resize, move, arena reuse and
   host vector modification between enqueue and completion. Recreate
   views after a shape or allocation change.
#. **Check the ordering.** Temporarily put all operations on one stream.
   If the mismatch disappears, draw the producer and consumer edges.
   For graphs, compare :doc:`immediate mode </tutorials/graph>`.

A known sentinel helps distinguish an untouched value from a corrupt one.
The :doc:`strided tile test </tutorials/strides>` verifies the unchanged
border in addition to every computed value.

.. _measure-kernels:

Measure a kernel interval
-------------------------

Use ``TimedEvent`` when you want to choose the exact markers. The
:doc:`two-stream tutorial </tutorials/events>` places the start after
the producer wait and the stop before download. For a host scope that
can wait on exit, use ``ScopedTimer`` from :header:`scoped_timer.h`.

.. code-block:: cuda

	std::future<std::chrono::nanoseconds> elapsed;
	{
		ns::ScopedTimer timer(stream);
		elapsed = timer.get_future();
		stream.fill(values.span(), 42);
	}
	std::cout << elapsed.get().count() << " ns\n";

Retrieve the future once. The timer destructor records the end event,
synchronizes the stream and fulfills the promise with a duration or an
exception. Calling ``get()`` inside the block would wait for a destructor
that has not run yet.

For repeatable timing, run an untimed warm-up, keep allocations outside
the interval and repeat the same operation enough times to see variation.
Time uploads, kernels and downloads separately before optimizing them.
The `CUDA Best Practices Guide <https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html>`_
covers bandwidth and device-memory measurements.

Route library logs
------------------

Register a callback before the first runtime lookup to capture startup
messages. Include ``<nucleus/logger.h>`` and ``<iostream>``.

.. code-block:: cpp

	ns::Logger::instance()->register_callback(
		[](const char * file, int line, const char * function,
		   ns::Logger::Level level, const char * message)
		{
			std::clog << file << '(' << line << ") " << function
			          << " [" << level << "] " << message << '\n';
		});

The callback receives a formatted message. Copy any text that needs to
outlive the call. Register an empty callback with ``register_callback({})``
to restore the built-in output. Configure the callback before launching
worker threads and make any shared log sink safe for concurrent use.
