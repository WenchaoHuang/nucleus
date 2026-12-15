Coordinate two streams
======================

A producer fills 65,536 integers with sevens. A consumer squares them and
downloads the result. The consumer must wait for the fill to finish, but
the CPU can submit both queues without waiting between them. Use an event
to express that dependency and two more events to time the kernel.

.. dropdown:: Complete source · events.cu

	:download:`Download events.cu <code/events.cu>` or get the
	`CMake project with all eight programs <../nucleus-tutorials.zip>`_.

	.. literalinclude:: code/events.cu
		:language: cuda
		:start-at: #include
		:tab-width: 4
		:linenos:

1. Create the queues and markers
--------------------------------

.. literalinclude:: code/events.cu
	:language: cuda
	:start-at: auto device
	:end-at: ns::Array<int> host
	:dedent: 1

Both streams belong to the same GPU. A newly constructed ``ns::Stream``
creates a non-blocking CUDA stream. Operations in two different streams
do not acquire a dependency just because the host submits one first.

* ``ready`` is an ordinary event. It marks completion of the producer's writes.
* ``start`` and ``stop`` are timed events. Their difference measures the
  interval on the consumer queue.
* The ``HostAllocator`` supplies page-locked memory for readback. The
  type ``Array<int>`` is the same for both buffers. The allocator tells
  you which pointer the CPU can dereference.

2. Put the dependency in the right place
----------------------------------------

.. raw:: html
	:file: ../images/events.svg

.. literalinclude:: code/events.cu
	:language: cuda
	:start-at: producer.fill
	:end-at: consumer.sync();
	:dedent: 1

Read the two queues from left to right. Recording ``ready`` after the fill
marks everything submitted to the producer up to that point.
``consumer.wait_for(ready)`` orders **later consumer operations** after the
recording. It returns control to the host so the host can submit the kernel.

The producer can accept further work after recording the event. That work
is outside this dependency. If the producer will overwrite the same
allocation on its next pass, record a second event after the consumer's
last read and wait for it on the producer before overwriting.

.. important::

	Queue the record before the wait. An event wait cannot protect a write
	that has not yet been associated with that event. Keep both the event
	and the referenced buffers alive until the example completes.

3. Measure the kernel interval
------------------------------

.. literalinclude:: code/events.cu
	:language: cuda
	:start-at: __global__
	:end-before: int main
	:tab-width: 4

The start marker follows the dependency. The stop marker precedes the
download. Subtract the two only after completion. The expression
``(stop - start).count()`` reports a duration in nanoseconds, converted
from the CUDA elapsed time. The unit of the return type does not imply
nanosecond measurement precision.

To include the download, submit the copy before recording ``stop``.
To measure end-to-end host latency, start a CPU clock before submission
and stop it after synchronization. For meaningful comparisons, warm up
the workload, repeat it and keep the measurement boundaries identical.

4. Choose the completion point
------------------------------

.. list-table::
	:header-rows: 1
	:widths: 44 56

	* - Operation
	  - What can proceed afterward
	* - ``consumer.wait_for(ready)``
	  - Subsequent consumer work waits for the event. The CPU continues submitting.
	* - ``ready.sync()``
	  - The CPU waits for work through the producer marker. The consumer may still be running.
	* - ``consumer.sync()``
	  - The CPU can inspect the downloaded buffer. The producer fill is complete by dependency.
	* - ``device->sync()``
	  - The CPU waits for previously submitted work across the device's streams.

This example uses the third choice. Waiting on ``stop`` alone would leave
the later host copy outside the completion guarantee.

5. Run the check
----------------

After :ref:`configuring the tutorials <build-tutorials>`, run these commands
from the root of the Nucleus checkout.

.. code-block:: text

	cmake --build build/tutorials --config Release --target events
	ctest --test-dir build/tutorials -C Release -R "^events$" -V

Look for ``Squared 65536 sevens in … ns``. The duration varies by run.
The program checks every downloaded integer against 49. Removing the
dependency can introduce a race even if a particular run still returns 49.

Try a different measurement
---------------------------

Move ``record(start)`` before ``wait_for(ready)``, rebuild and compare
several runs.

.. dropdown:: Interpret the change

	The interval can now include time spent waiting for the producer.
	If the producer finished before the consumer reached the marker, this
	extra time may be small. A shorter interval in one run is insufficient
	evidence of a faster kernel.

For pool allocations that cross streams, see :doc:`/guide/allocators`.
For the polling and native handle interfaces, see :doc:`/api/streams`.
