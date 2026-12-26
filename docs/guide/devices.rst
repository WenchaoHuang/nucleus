Choose a device
===============

Nucleus discovers CUDA devices when the runtime singleton is first used.
Choose the GPU before creating the objects that own its resources. In a
multi-GPU process, keep the choice visible at the point of allocation
and submission.

Inspect the visible GPUs
------------------------

The tutorials assume device 0 exists. In an application that must run on
different machines, enumerate the available devices before choosing one.
The following program can live in a host translation unit such as
``devices.cpp``.

.. code-block:: cpp

	#include <nucleus/device.h>
	#include <nucleus/runtime.h>
	#include <iostream>

	int main()
	{
		const auto runtime = ns::Runtime::version();
		const auto driver = ns::Runtime::driver_version();
		std::cout << "Runtime " << runtime.major << '.' << runtime.minor
		          << ", driver " << driver.major << '.' << driver.minor << '\n';

		for (auto device : ns::Runtime::devices())
		{
			std::cout << "GPU " << device->id() << " has "
			          << device->free_memory_size() / (1024 * 1024)
			          << " MiB free\n";
		}
	}

IDs are CUDA ordinals in the process's visible device list.
``Runtime::device(i)`` indexes that list directly. The list owns the
objects for the lifetime of the runtime. Do not delete a returned device
pointer. The free byte count is a snapshot and can change between calls.

``ns::VERSION`` identifies the Nucleus library. ``Runtime::version()``
identifies the CUDA runtime, and ``driver_version()`` reports the driver's
CUDA version. Record all three when investigating a machine-specific issue.

Select by properties
--------------------

In a ``.cu`` file you can inspect ``device->properties()``. It returns a
pointer to a ``cudaDeviceProp``. Include the CUDA runtime definitions
when inspecting the fields directly.

.. code-block:: cuda

	#include <cuda_runtime.h>
	#include <nucleus/device.h>
	#include <nucleus/runtime.h>
	#include <iostream>

	for (auto device : ns::Runtime::devices())
	{
		const auto * properties = device->properties();
		std::cout << properties->name << "  sm_"
		          << properties->major << properties->minor << '\n';
	}

Place the loop inside your application's entry point. The major and minor
numbers describe the compute capability. Use those values to choose a
CUDA architecture in :doc:`installation`.

Keep resources on the same GPU
------------------------------

The following sequence uses one explicit stream and a four-element transfer
to check each GPU. Include ``array.h``, ``device.h``, ``runtime.h``,
``stream.h`` and ``launch_utils.cuh`` from the ``nucleus`` directory,
plus ``<array>`` and ``<iostream>``.

.. code-block:: cuda

	for (auto device : ns::Runtime::devices())
	{
		device->set_current();
		ns::Stream stream(device);
		ns::Array<int> values(device->default_allocator(), 4);
		std::array<int, 4> host{};

		stream.fill(values.span(), device->id());
		stream.copy(host, values.cspan()).sync();
		std::cout << "GPU " << host.front() << '\n';
	}

``set_current()`` selects the CUDA device on the calling thread. It does
not change the runtime default allocator. A count-only construction such
as ``ns::Array<int> values(4)`` would use that process-wide allocator,
initially associated with device 0. Pass the chosen device's allocator
explicitly in code that can run on more than one GPU.

For :doc:`CUDA symbol copies </api/streams>` on an explicit stream,
the current device selects which GPU's symbol to read or write. For
example, select GPU 1 after creating a stream on GPU 0 to update GPU 1's
constant memory through that stream.

Organize a multi-GPU workload
-----------------------------

The loop above completes each device in turn. For independent partitions
that can execute concurrently, separate submission from collection.

#. Split the input into disjoint ranges. Associate each range with its
   own device, stream, allocator and output buffer.
#. On each submission thread, select the intended device before creating
   resources or making raw CUDA calls. Submit each partition's work and
   readback. Keep the owners alive after leaving the submission loop.
#. In a second pass, wait on each stream or completion event before
   consuming that partition's host output.
#. Combine host results in the original range order. Do not pass a device
   pointer to another GPU on the assumption that direct access is available.

The :example:`multi_gpu` example uses two devices to produce separate
images on Windows. For a single GPU with two queues, use
:doc:`/tutorials/events` instead.

Mix Nucleus with CUDA calls
---------------------------

When a third-party routine accepts a ``cudaStream_t``, pass
``stream.handle()`` so its commands participate in the same queue.
Select the matching device first. Keep the Nucleus stream alive until
the routine's work is complete. The native handle is borrowed.

A stream obtained from ``device->default_stream()`` wraps the CUDA
default stream. Its native handle can be null. Use an explicitly
constructed stream when a library requires a non-default stream. When
you need a defined order between different streams, express it with
events.

See :doc:`/api/runtime` for device, error and version queries.
