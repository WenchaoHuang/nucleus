API reference
=============

The public headers live under ``include/nucleus/``. The host namespace is
``ns``. Headers with the ``dev_`` prefix provide device views and accessors
in ``ns::dev``, abbreviated as ``dev`` by default. Include the headers your
translation unit uses and link ``Nucleus::nucleus``.

Use the :ref:`symbol index <genindex>` to look up documented C++ names.
Each section below links to the corresponding public declarations on GitHub.

Find an operation
-----------------

.. list-table::
	:header-rows: 1
	:widths: 35 34 31

	* - Operation
	  - Reference
	  - Working example
	* - Enumerate devices and inspect errors
	  - :doc:`runtime`
	  - :doc:`/guide/devices`
	* - Allocate a vector or access a subrange
	  - :doc:`views`
	  - :doc:`/tutorials/copies`
	* - Map a matrix or volume
	  - :ref:`mdspan-reference`
	  - :doc:`/tutorials/strides`
	* - Submit copies, fills and kernels
	  - :doc:`streams`
	  - :doc:`/tutorials/first-kernel`
	* - Order work on separate queues
	  - :ref:`event-reference`
	  - :doc:`/tutorials/events`
	* - Record dependencies and update parameters
	  - :doc:`graphs`
	  - :doc:`/tutorials/graph`
	* - Manage temporary storage
	  - :doc:`memory`
	  - :doc:`/tutorials/scratch`
	* - Upload, sample and write pixels
	  - :doc:`images`
	  - :doc:`/tutorials/images`

Header index
------------

**Runtime and diagnostics**
	:header:`runtime.h`, :header:`device.h`, :header:`version.h` and
	:header:`logger.h` cover runtime state, device properties, versions
	and messages. :header:`fwd.h` provides forward declarations.
	:header:`macros.h` contains the namespace and assertion macros.

**Linear storage**
	:header:`array.h`, :header:`array_2d.h` and :header:`array_3d.h`
	own typed allocations. :header:`span.h` defines the host view.
	:header:`dev_span.h` and :header:`dev_mdspan.h` provide the
	one-dimensional, packed multidimensional and general strided views.

**Execution**
	:header:`stream.h` and :header:`graph.h` declare submission APIs.
	Include :header:`launch_utils.cuh` in a CUDA translation unit for
	kernel launches, typed fills and CUDA symbol operations.
	:header:`event.h` and :header:`scoped_timer.h` cover synchronization
	and timing.

**Allocation**
	:header:`allocator.h` defines allocator interfaces and pinned host
	storage. :header:`memory_pool.h` provides a stream-ordered device
	allocator. :header:`scratch_arena.h` divides a backing allocation
	into temporary views.

**Image storage**
	:header:`image.h` and :header:`image_ptr.h` define shared resources
	and transfer positions. Choose :header:`image_1d.h`, :header:`image_2d.h`,
	:header:`image_3d.h` or :header:`image_cube.h` by dimensionality.
	:header:`format.h` maps element types to storage formats.

**Sampling and writing**
	:header:`texture.h`, :header:`sampler.h` and :header:`surface.h`
	manage bindings on the host. :header:`dev_texture.h` and
	:header:`dev_surface.h` expose device accessors.

**Utilities**
	:header:`utility.h` provides ``ceil_div``, ``align_up``,
	``aligned_end_offset`` and ``cubemap_texel_to_direction``.
	:header:`vector_types.h` and :header:`vector_traits.h` provide
	vector types, concepts such as ``float3_like`` and the
	``scalar_type_t`` alias for a vector's component type.

Host and device boundaries
--------------------------

The following host-only includes are sufficient to allocate a device
array and submit a copy. A host compiler does not need to parse a kernel
definition for these operations.

.. code-block:: cpp

	#include <nucleus/array.h>
	#include <nucleus/device.h>
	#include <nucleus/runtime.h>
	#include <nucleus/stream.h>

In the ``.cu`` file that launches kernels, add the launch definitions and
the view headers used by the kernel signature.

.. code-block:: cuda

	#include <nucleus/dev_span.h>
	#include <nucleus/dev_mdspan.h>
	#include <nucleus/launch_utils.cuh>

A host function can build a device view and query its extents. Access
the elements where the underlying memory is accessible. Keeping this
distinction explicit also helps when an allocator supplies pinned host
storage to an ``Array``.
