Render a Julia set
==================

Generate the documentation cover image with a single kernel launch. The
program uses packed RGB pixels, a two-dimensional device view and a
binary PPM file. It runs without a window system or an image library.

.. figure:: ../images/julia.webp
	:figclass: julia
	:alt: A wide, rotationally symmetric fractal with curled teal edges and gold bands on a dark field.

	The reference frame uses 1,800 × 840 pixels and four samples per pixel.

.. dropdown:: Complete source · julia.cu

	:download:`Download julia.cu <code/julia.cu>` or get the
	`CMake project with all eight programs <../nucleus-tutorials.zip>`_.

	.. literalinclude:: code/julia.cu
		:language: cuda
		:start-at: #include
		:tab-width: 4
		:linenos:

1. Choose a file and memory layout
----------------------------------

.. literalinclude:: code/julia.cu
	:language: cuda
	:start-at: struct Pixel
	:end-at: static_assert
	:tab-width: 4

Each ``Pixel`` holds red, green and blue in file order. The compile-time
check ensures every pixel occupies three bytes. There is no padding to
remove during readback. A ``Pixel`` here is an ordinary element of
linear memory. It requires no texture format registration.

.. literalinclude:: code/julia.cu
	:language: cuda
	:start-at: constexpr int width
	:end-at: std::vector<Pixel>
	:dedent: 1

The grid contains 1,512,000 pixels. The device allocation and host vector
each hold 4,536,000 bytes of pixel data. A tightly packed row has a pitch
of 5,400 bytes.

2. Map pixels into the complex plane
------------------------------------

.. literalinclude:: code/julia.cu
	:language: cuda
	:start-at: __global__
	:end-before: int main
	:tab-width: 4

The thread coordinates are integer pixel positions. The next step converts
each position to a complex number. The view spans 3.4 units horizontally.
Using the same step for both axes preserves the aspect ratio, so changing
the image height changes the vertical field of view.

Each thread evaluates four positions inside its pixel. The offsets
0.25 and 0.75 on each axis form a 2 × 2 sample grid. Averaging their
colors reduces jagged edges along the fine spirals.

Notice the final ``pixels(y, x)``. A thread computes coordinates as x,
then y. The span's first axis is the row, so the write passes y first.

3. Iterate and color a sample
-----------------------------

The recurrence is **z ← z² + c**. The pixel supplies the initial real
and imaginary coordinates of z. Every thread uses the same complex
constant, **c = −0.8 + 0.156i**.

.. literalinclude:: code/julia.cu
	:language: cuda
	:start-at: __device__ float3 color_at
	:end-before: __global__
	:tab-width: 4

#. Compute the new real component in a temporary. The imaginary component
   still needs the old x when evaluating ``2 * x * y``.
#. Test the squared radius against 256. Comparing squared values avoids
   a square root at every iteration.
#. For an escaping point, use the iteration count and radius to interpolate
   between adjacent palette entries. The logarithm spaces out the bands.
#. If a point survives all 240 iterations, give it the interior color.

The iteration limit bounds the work per sample. Neighboring pixels can
need different numbers of iterations, which makes this a useful example
for :ref:`measuring kernel time <measure-kernels>`.

4. Cover every output pixel
---------------------------

.. literalinclude:: code/julia.cu
	:language: cuda
	:start-at: const dim3 block
	:end-at: stream.sync();
	:dedent: 1

With 16 × 16 threads per block the grid has 113 × 53 blocks. It covers
1,808 × 848 positions, so the guard at the top of the kernel matters on
the last row and column of blocks. The packed layout permits one linear
copy of ``frame.size()`` typed elements.

5. Save and inspect the file
----------------------------

.. literalinclude:: code/julia.cu
	:language: cuda
	:start-at: std::ofstream file
	:end-at: file.close();
	:dedent: 1

PPM's ``P6`` header specifies width, height and the maximum channel
value. Open in binary mode to preserve every channel byte on Windows.
The write uses ``frame.size_bytes()`` because the output stream takes
a byte count. Compare that with the element count in the download.

After :ref:`configuring the tutorials <build-tutorials>`, run these commands
from the root of the Nucleus checkout.

.. code-block:: text

	cmake --build build/tutorials --config Release --target julia
	ctest --test-dir build/tutorials -C Release -R "^julia$" -V

.. code-block:: text

	Wrote julia.ppm (1800 x 840)

CTest writes the file in ``build/tutorials/``. If you start the executable
directly, look in your current working directory. Open it in a PPM viewer.
If FFmpeg is installed, you can also convert it to PNG.

.. code-block:: bash

	ffmpeg -i build/tutorials/julia.ppm julia.png

Check for a dark background, paired spirals and smooth edges. A skewed
frame suggests a size or pitch error. A missing strip at the right or
bottom suggests the grid dimensions were rounded down.

Try your own frame
------------------

Change the imaginary component from ``0.156f`` to ``0.2f`` and render
again. Keep the original file under a different name to compare the
shapes. For an interactive version, :example:`julia_set` uses a time-varying
constant and sends frames to a Windows display. To process a frame with a
texture and surface, continue with :doc:`images`.
