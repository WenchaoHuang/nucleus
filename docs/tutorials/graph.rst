Replay a CUDA graph
===================

Initialize two arrays, add them and copy the sum to pinned host memory.
A graph lets you submit those four operations repeatedly. The first two
runs use ``2 + 10``. The next two use ``5 + 10`` with the same dependencies.

.. dropdown:: Complete source · graph.cu

	:download:`Download graph.cu <code/graph.cu>` or get the
	`CMake project with all eight programs <../nucleus-tutorials.zip>`_.

	.. literalinclude:: code/graph.cu
		:language: cuda
		:start-at: #include
		:tab-width: 4
		:linenos:

1. Draw the dependencies
------------------------

.. raw:: html
	:file: ../images/graph.svg

The two fills write different arrays, so neither depends on the other.
The add kernel reads both and writes its result into ``a``. The last
copy reads ``a``. The graph is free to schedule independent nodes in
either order. Actual overlap depends on the workload and hardware.

.. literalinclude:: code/graph.cu
	:language: cuda
	:start-at: __global__
	:end-before: int main
	:tab-width: 4

The kernel takes a mutable span for ``a`` and a read-only span for ``b``.
Both have the same element count. With 256 elements a single block
of 256 threads is sufficient.

2. Allocate once, outside the replay loop
-----------------------------------------

.. literalinclude:: code/graph.cu
	:language: cuda
	:start-at: auto device
	:end-at: ns::Graph graph;
	:dedent: 1

Kernel arguments and copy nodes include addresses. Keep the allocations
alive across every submission that references those addresses. Moving
a pointer into a graph does not transfer ownership. If an allocation
changes, record the operations again with the replacement pointer.

3. Record the four nodes
------------------------

.. literalinclude:: code/graph.cu
	:language: cuda
	:start-at: graph.restart();
	:end-at: graph.copy(
	:dedent: 2

#. ``restart()`` returns the record position to the first node. The
   graph object retains cached information from earlier passes.
#. Each ``graph.fill`` returns an ``ns::Graph::Dep`` handle. Leave out the
   dependency list to make both nodes roots.
#. Pass both handles in ``{ left, right }`` before the grid and block
   dimensions. The second pair of parentheses supplies the kernel arguments.
#. Pass ``{ sum }`` as the final argument to the copy. Without this edge,
   the copy could see the initialized input before the addition.

.. note::

	``graph.fill(b.span(), 10)`` assigns the integer 10 to each element.
	``graph.memset(b.span(), 10)`` would set each byte to ``0x0a``, giving
	``0x0a0a0a0a`` for a 32-bit integer. These units match :doc:`/api/streams`.

4. Submit twice, then change a parameter
----------------------------------------

.. literalinclude:: code/graph.cu
	:language: cuda
	:start-at: for (int value
	:end-before: return 0;
	:dedent: 1

``execute(stream)`` submits work to the stream. The first submission builds
the executable graph. Calling it again without recording reuses that work
description. Each replay includes the two fills, so the previous sum does
not accumulate.

On the next outer iteration the code calls ``restart()`` and records the
same sequence with ``value = 5``. Nucleus compares node functions,
dependencies and parameter data against its cache. It can update a changed
parameter and rebuild the executable if necessary. Keep the graph object
outside the loop to allow reuse.

The host waits before checking the pinned output and submitting the next
iteration. If you need multiple results in flight, plan separate output
storage and completion events for each live result.

5. Read the four results
------------------------

After :ref:`configuring the tutorials <build-tutorials>`, run these commands
from the root of the Nucleus checkout.

.. code-block:: text

	cmake --build build/tutorials --config Release --target graph
	ctest --test-dir build/tutorials -C Release -R "^graph$" -V

.. code-block:: text

	12
	12
	15
	15

Every line prints the first element after verifying all 256 results. To
test a change in topology, insert
``sum = graph.barrier({ sum })`` before the download on the second recording.
The output should stay the same because the barrier preserves the dependency.

Debug a graph as a stream
-------------------------

Temporarily replace ``graph.restart()`` with ``graph.restart(stream)``.
In immediate mode the operations run on that stream as you issue them,
and ``execute`` submits nothing. The inner loop now reads the same
completed result twice. To reproduce two **computations**, put the
recording statements inside the replay loop for this experiment.

A result that works in immediate mode but fails in graph mode is a reason
to inspect the dependency list. The stream supplies submission order that
independent graph nodes do not have. See :doc:`/api/graphs` for barriers
and empty operations.

To inspect a larger graph, run the :ref:`graph example <inspect-graph>`.
It labels each operation, exports the dependencies to ``graph.dot`` and
reports how often Nucleus updated or replayed the executable.
