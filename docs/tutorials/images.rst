Sample and write images
=======================

Double every value in a 4 × 3 floating-point image, then read back a 2 × 2
rectangle. You will use four distinct objects. An image owns storage, a
texture samples it, a surface accepts writes and an ``ImagePtr`` describes
a location for a transfer.

.. dropdown:: Complete source · images.cu

	:download:`Download images.cu <code/images.cu>` or get the
	`CMake project with all eight programs <../nucleus-tutorials.zip>`_.

	.. literalinclude:: code/images.cu
		:language: cuda
		:start-at: #include
		:tab-width: 4
		:linenos:

1. Upload a known pattern
-------------------------

.. literalinclude:: code/images.cu
	:language: cuda
	:start-at: constexpr size_t width
	:end-at: stream.memcpy_2d(src
	:dedent: 1

The host image has four floats in each row, with no padding. Its pitch is
``4 * sizeof(float)`` bytes. The copy takes a width of **four pixels**
and a height of **three rows**. Keep these quantities separate even when
the source is tightly packed.

.. code-block:: text

	    x = 0  1  2  3
	y = 0   0  1  2  3
	    1   4  5  6  7
	    2   8  9 10 11

``src.data()`` produces an ``ns::ImagePtr<float>`` containing the CUDA array
handle and a position. There is no host-accessible pointer to the pixel
array. The storage for ``dst`` is independent, so no writes can change
neighboring input samples.

2. Choose the sampling convention
---------------------------------

.. literalinclude:: code/images.cu
	:language: cuda
	:start-at: ns::Sampler sampler
	:end-at: ns::Surface2D<float> surface
	:dedent: 1

Point sampling makes the expected values exact for this test.
The kernel uses normalized coordinates and reads numbers that represent
linear data, so the example explicitly disables sRGB conversion. The
texture and surface each retain their bound image. Keep those host objects
alive while their device accessors are in use.

If you use unnormalized coordinates instead, pass pixel centers such as
``(1.5f, 1.5f)`` and choose an appropriate address mode such as
``AddressMode::Clamp`` on both axes. With normalized coordinates the same
pixel center in this image is ``(0.375f, 0.5f)``.

3. Launch one thread per output pixel
-------------------------------------

.. literalinclude:: code/images.cu
	:language: cuda
	:start-at: __global__
	:end-before: int main
	:tab-width: 4

Subtracting or adding a half pixel has a visible effect when filtering.
To sample the center of pixel ``(x, y)``, add 0.5 on each axis before
dividing by the dimension. In this example the source and destination
have identical dimensions.

The surface call is ``write(value, x, y)``. Its coordinates are integer
pixel indices. The wrapper handles the conversion of the x coordinate to
the byte offset required by CUDA. Keep x and y in this order even if a
matrix kernel elsewhere uses ``matrix(y, x)``.

.. literalinclude:: code/images.cu
	:language: cuda
	:start-at: stream.launch
	:end-at: stream.launch
	:dedent: 1

The accessors are lightweight handles passed by value. The 8 × 8 block
covers the 4 × 3 destination and the bounds check excludes the extra
threads. The upload precedes this kernel on the same stream.

4. Download just the requested rectangle
----------------------------------------

.. literalinclude:: code/images.cu
	:language: cuda
	:start-at: std::array<float, 4> region
	:end-at: stream.sync();
	:dedent: 1

``dst.cdata().offset(1, 1)`` starts at the second column and second row.
It creates a shifted view of the copy origin without changing ``dst``.
The download writes two floats per row, so the packed destination pitch
is eight bytes. The offsets and region dimensions are in pixels.

.. list-table::
	:header-rows: 1

	* - Coordinate
	  - Input
	  - Output
	  - Host slot
	* - ``(1, 1)``
	  - 5
	  - 10
	  - ``region[0]``
	* - ``(2, 1)``
	  - 6
	  - 12
	  - ``region[1]``
	* - ``(1, 2)``
	  - 9
	  - 18
	  - ``region[2]``
	* - ``(2, 2)``
	  - 10
	  - 20
	  - ``region[3]``

5. Run and inspect the pixels
-----------------------------

After :ref:`configuring the tutorials <build-tutorials>`, run these commands
from the root of the Nucleus checkout.

.. code-block:: text

	cmake --build build/tutorials --config Release --target images
	ctest --test-dir build/tutorials -C Release -R "^images$" -V

.. code-block:: text

	10 12 18 20

If the first row looks correct and the second is displaced, check the
destination pitch first. If the entire result is shifted, compare the
normalized coordinates with the image offset. Only the texture fetch
uses normalized coordinates here.

Try interpolation
-----------------

Set ``filter_mode`` to ``ns::FilterMode::Linear`` and change the horizontal
coordinate to ``(x + 1.0f) / dst.width()``. Keep the vertical coordinate
at the pixel center. Update the expected output before rerunning.

.. dropdown:: Check the interpolated values

	The first sample now lies halfway between 5 and 6. Their average
	is 5.5, which becomes 11 after doubling. The four values are
	``11 13 19 21``. For this region, each pair lies inside the image.
	At an edge, the address mode determines the neighboring value.

See :doc:`/api/images` for layered images and mip levels, and NVIDIA's
`texture filtering guide <https://docs.nvidia.com/cuda/archive/12.9.0/cuda-c-programming-guide/index.html#linear-filtering>`_
for the underlying interpolation rules.
