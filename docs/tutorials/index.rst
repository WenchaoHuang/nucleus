Tutorials
=========

Each lesson is a standalone CUDA C++20 program. Learn the upload, launch and
readback sequence first, then choose a task. All programs run on one GPU
without a window system. The last one renders a Julia set. For an animated
scene, continue with the :ref:`Silicon-28 example <silicon-28>`.

**Get the code** · `Download the complete tutorial project <../nucleus-tutorials.zip>`_
or use ``docs/tutorials/code`` in the repository. Both contain the same
CMake file and eight source files. The library is installed separately.

Choose a lesson
---------------

.. list-table::
	:header-rows: 1
	:widths: 36 23 41

	* - Lesson
	  - Target
	  - What you verify
	* - :doc:`first-kernel`
	  - ``first_kernel``
	  - All 1,003 results including the last partial block.
	* - :doc:`copies`
	  - ``copies``
	  - A short copy preserves the destination tail.
	* - :doc:`strides`
	  - ``strides``
	  - A tile write leaves the surrounding cells unchanged.
	* - :doc:`events`
	  - ``events``
	  - A consumer kernel sees the producer's writes.
	* - :doc:`scratch`
	  - ``scratch``
	  - Three passes use the same 64-byte arena.
	* - :doc:`graph`
	  - ``graph``
	  - Updating a parameter changes the result on replay.
	* - :doc:`images`
	  - ``images``
	  - A texture read and surface write produce four expected pixels.
	* - :doc:`julia`
	  - ``julia``
	  - A two-dimensional grid produces a complete RGB image.

Build once and run all lessons
------------------------------

Complete :doc:`/guide/installation` first, including the tutorial configuration.
From the Nucleus root, use the same shell and build directory.

.. code-block:: text

	cmake --build build/tutorials --config Release --parallel
	ctest --test-dir build/tutorials -C Release --output-on-failure

A successful run ends with ``100% tests passed, 0 tests failed out of 8``.
The first seven programs compare GPU results with host expectations. The
renderer checks that it wrote the image file. Inspect the image separately
using the checks in :doc:`julia`.

Work on a single lesson
-----------------------

Select a program using the target name in the table. This example compiles
only the strided view lesson and prints its complete output.

.. code-block:: text

	cmake --build build/tutorials --config Release --target strides
	ctest --test-dir build/tutorials -C Release -R "^strides$" -V

Open ``strides.cu`` and make the change in the exercise at the end of the
lesson. Rebuild the target each time. If you change an expected result,
update the CPU comparison too. For a CTest failure the program's exit code
and output are more useful than the final test count.

Pick a path for your application
--------------------------------

**Numerical code.** Start with :doc:`copies` and :doc:`strides`. Learn which
units belong in a pitch, a stride and a count before working with external
buffers. Continue to :doc:`scratch` to move temporary allocations outside a loop.

**Pipelines.** Start with :doc:`events` and draw the producer and consumer
queues. Move to :doc:`graph` when the same set of operations repeats with
different inputs. Use :doc:`/guide/debugging` to check your measurements.

**Rendering.** Start with :doc:`julia` for a complete frame in linear memory.
Then use :doc:`images` for filtered input, surface output and region transfers.
The :doc:`example catalog </guide/examples>` includes interactive Windows programs.
