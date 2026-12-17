Nucleus Documentation
=====================

.. container:: atom

	.. raw:: html

		<div class="atom-player">
			<img src="_static/silicon.webp" width="1536" height="768"
				alt="Four teal valence electrons surround a silicon nucleus and two inner electron shells.">
		</div>

	:ref:`Render Silicon-28 <silicon-28>` with five CUDA kernels on one stream.

Nucleus is a C++20 library for CUDA. It gives your GPU buffers an owner, passes
typed views to kernels and puts copies and launches on an explicit stream.
You write the kernel in CUDA C++ and choose when the host needs its results.

Start with :doc:`guide/installation` and :doc:`tutorials/first-kernel`.
If you already have a CUDA project, use the :doc:`api/index` to find the
header and calling convention for a particular operation.

Key features
------------

* **Device memory.** Allocate a vector, grid or volume with
  :doc:`arrays <api/views>`. Use a span to process only a range, or use
  :doc:`explicit strides <tutorials/strides>` to update a tile inside a larger grid.
* **Data movement.** :doc:`Copy and fill buffers <tutorials/copies>` using
  element counts, byte pitches and read-only sources.
* **Execution.** :doc:`Connect streams with events <tutorials/events>`,
  time a kernel and :doc:`replay a graph <tutorials/graph>` with new arguments.
* **Temporary storage.** :doc:`Reuse a scratch arena <tutorials/scratch>`
  across passes or allocate from a stream-ordered memory pool.
* **Images.** :doc:`Sample textures and write surfaces <tutorials/images>`.
  Read back a rectangle with ``ImagePtr`` without copying the full frame.

.. note::

	Nucleus |version| is under active development. Use the headers, sample
	programs and documentation from the same checkout. The API can change
	between commits.

Core concepts
-------------

A GPU operation has three parts. The **owner** keeps the memory alive, the
**view** tells the kernel which elements it can address, and the **stream**
determines when the kernel can use them.

.. list-table::
	:header-rows: 1
	:widths: 30 70

	* - Object
	  - Role in a program
	* - :doc:`Runtime and Device <api/runtime>`
	  - Enumerate visible GPUs. Choose the device that supplies the allocator and stream.
	* - :doc:`Array <api/views>`
	  - Hold an allocation until its last queued use completes.
	* - :doc:`Span and MDSpan <api/views>`
	  - Describe elements and dimensions without taking ownership or copying data.
	* - :doc:`Stream and Event <api/streams>`
	  - Order operations on one queue and mark the points another queue must wait for.
	* - :doc:`Graph <api/graphs>`
	  - Express dependencies once and submit the same computation repeatedly.

From host to device and back
----------------------------

The :doc:`first program <tutorials/first-kernel>` transforms 1,003 integers.
These four lines are the complete submission sequence.

.. literalinclude:: tutorials/code/first_kernel.cu
	:language: cuda
	:start-at: stream.memcpy(values.span()
	:end-at: stream.sync();
	:dedent: 1

#. **Upload.** Copy the values of a host vector into a device allocation.
#. **Compute.** Pass the device view to a kernel that replaces each value
   with twice its input plus one.
#. **Download.** Copy from a read-only view back into the original vector.
#. **Wait.** Once ``sync()`` returns, compare the result with a CPU calculation.

Commands in a stream execute in order. There is no need for a host wait
between these steps. When you split the work across streams, add an
:doc:`event dependency <tutorials/events>` at the point where data changes hands.

Where to go next
----------------

* :doc:`tutorials/index` includes a downloadable CMake project with eight programs.
* :doc:`guide/devices` explains how to give each GPU its own resources.
* :doc:`guide/examples` maps the repository examples to specific techniques.
* :doc:`guide/debugging` helps isolate compilation, copy and launch failures.

.. toctree::
	:hidden:

	guide/installation
	tutorials/first-kernel

.. toctree::
	:hidden:
	:caption: Tutorials

	Learning path <tutorials/index>
	tutorials/copies
	tutorials/strides
	tutorials/events
	tutorials/scratch
	tutorials/graph
	tutorials/images
	tutorials/julia

.. toctree::
	:hidden:
	:caption: User guide

	guide/devices
	guide/allocators
	guide/debugging
	guide/examples

.. toctree::
	:hidden:
	:caption: API reference

	Header index <api/index>
	api/runtime
	api/views
	api/streams
	api/graphs
	api/memory
	api/images
