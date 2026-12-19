Index a strided tile
====================

Update a 3 × 2 rectangle inside a 6 × 4 array. A row of the rectangle has
three values, but the next row starts six elements later. A strided
``MDSpan`` expresses that gap without packing the rectangle into a second
allocation.

.. dropdown:: Complete source · strides.cu

	:download:`Download strides.cu <code/strides.cu>` or get the
	`CMake project with all eight programs <../nucleus-tutorials.zip>`_.

	.. literalinclude:: code/strides.cu
		:language: cuda
		:start-at: #include
		:tab-width: 4
		:linenos:

1. Lay out the parent grid
--------------------------

.. literalinclude:: code/strides.cu
	:language: cuda
	:start-at: constexpr size_t width
	:end-at: stream.fill
	:dedent: 1

The constructor takes **width, height**. The corresponding matrix shape
is **rows, columns**. For this allocation, ``grid.extent(0)`` is 4,
``grid.extent(1)`` is 6 and ``grid.stride(0)`` is 6. The last axis has
stride 1. With four-byte integers, ``grid.pitch()`` is 24 **bytes**.

The packed ``grid.span()`` retains dimensions for a kernel. In device code
``grid_view(y, x)`` and ``grid_view[y][x]`` identify the same value.
The CPU can query sizes and form a pointer offset, but it cannot read
ordinary device memory by dereferencing that pointer.

2. Select a rectangle
---------------------

.. literalinclude:: code/strides.cu
	:language: cuda
	:start-at: auto tile = grid.subspan
	:end-at: auto tile = grid.subspan
	:dedent: 1

``subspan(x, y, width, height)`` borrows part of the grid. You can also
call it on ``grid.span()`` or on another tile. The returned view has
the type used by the kernel below.

.. literalinclude:: code/strides.cu
	:language: cuda
	:start-at: using Shape
	:end-at: using Tile

``DExtents<size_t, 2>`` describes a shape whose two sizes arrive at runtime.
``LayoutStride`` keeps a separate element stride for each axis.
``grid.subspan<3, 2>(1, 1)`` selects the same rectangle with a fixed
shape of type ``dev::Extents<size_t, 2, 3>``.

The pointer starts at row 1, column 1, or offset 7. The shape is two rows
by three columns. The strides **belong to the parent**, so they remain
``{6, 1}``. For a tile index ``(y, x)`` the parent offset is
``7 + y * 6 + x``. The writes land at offsets 7, 8, 9, 13, 14 and 15.

.. raw:: html

	<figure hidden class="ns-demo" id="tile-demo">
		<figcaption>Move the 3 × 2 tile inside its parent</figcaption>
		<div class="ns-controls">
			<label>Column <input type="range" min="0" max="3" value="1" id="tile-x"></label>
			<label>Row <input type="range" min="0" max="2" value="1" id="tile-y"></label>
			<button type="button">Reset</button>
		</div>
		<ol class="ns-cells" aria-label="Grid values and linear offsets"></ol>
		<output aria-live="polite"></output>
	</figure>

.. tip::

	``tile.size()`` counts six logical elements. The largest relative
	offset is ``1 * 6 + 2 = 8``, so ``tile.mapping().required_span_size()``
	is nine. Copying six consecutive integers from the base pointer would
	pick up three elements outside the tile and miss the second row.

3. Compute both thread coordinates
----------------------------------

.. literalinclude:: code/strides.cu
	:language: cuda
	:start-at: __global__
	:end-before: int main
	:tab-width: 4

The grid x coordinate indexes columns, so its bound is ``extent(1)``.
The grid y coordinate indexes rows and uses ``extent(0)``. The formula
``10 * y + x`` makes transposed axes easy to spot. In C++20 use
``tile(y, x)`` for multidimensional indexing.

.. literalinclude:: code/strides.cu
	:language: cuda
	:start-at: stream.launch
	:end-at: stream.sync();
	:dedent: 1

A single 8 × 8 block covers this small rectangle. For larger rectangles,
divide each tile extent by the corresponding block dimension and round
each quotient up. The download uses the full packed **parent** element
count so every untouched neighbor participates in the check.

4. Verify the border
--------------------

After :ref:`configuring the tutorials <build-tutorials>`, run these commands
from the root of the Nucleus checkout.

.. code-block:: text

	cmake --build build/tutorials --config Release --target strides
	ctest --test-dir build/tutorials -C Release -R "^strides$" -V

.. code-block:: text

	-1 -1 -1 -1 -1 -1
	-1 0 1 2 -1 -1
	-1 10 11 12 -1 -1
	-1 -1 -1 -1 -1 -1

If both rows are written into the second row of the parent, check whether
you used the tile width as its row stride. If the second row is far away
or the kernel fails, check whether you supplied bytes to ``LayoutStride``.

Copy a rectangle on the device
------------------------------

Use the tile directly to copy just its logical elements. Here the
destination is packed and each integer is converted to a float.

.. code-block:: cuda

	ns::Array2D<float> values(device->default_allocator(), 3, 2);
	stream.copy(values.span(), tile);
	stream.fill(tile, -1);
	stream.sync();

The fill touches the six cells of the original tile after their
values have been copied. It leaves the surrounding border intact.

.. _pitched-copies:

Copy a rectangle to the host
----------------------------

To read only the tile, use the first element, row pitch and logical
width and height. Replace the full-grid download above with the calls
below and adapt the check to the six-element result.

.. code-block:: cuda

	std::array<int, 6> packed{};
	stream.memcpy_2d(static_cast<void*>(packed.data()), 3 * sizeof(int),
	                 tile.data_handle(), tile.stride(0) * sizeof(int),
	                 tile.extent(1) * sizeof(int), tile.extent(0));
	stream.sync();

The destination pitch is 12 bytes and the source pitch is 24 bytes.
The copy reads three integers per row. The expected flat output is
``0 1 2 10 11 12``. The reverse direction uses the host pitch as the
source pitch.

Extend the pattern to a volume
------------------------------

An ``ns::Array3D<float>(allocator, width, height, depth)`` has packed
strides ``{height * width, width, 1}``. In the kernel use
``volume(z, y, x)``. Use ``volume.subspan(x, y, z, w, h, d)`` to select an
interior box. The box keeps both the row and plane strides of the parent.
Pass the box to ``copy`` or ``fill`` for device operations. For a pitched
host transfer, pass its data handle, the parent pitch and the parent
slice height to ``memcpy_3d`` as described in :doc:`/api/streams`.

For layout choices, static dimensions and byte views see :doc:`/api/views`.
