Examples
========

The repository ships eleven example programs in addition to the eight
:doc:`tutorials </tutorials/index>`. The examples focus on specific
library features and benchmarks. Build them as part of Nucleus itself.

Build a first example
---------------------

Run the following commands after configuring the library in
:doc:`installation`. The examples are disabled by default.

.. code-block:: text

	cmake -S . -B build/library -DNUCLEUS_BUILD_EXAMPLES=ON
	cmake --build build/library --config Release --target default_allocator

.. tab-set::

	.. tab-item:: Linux
		:sync: linux

		.. code-block:: bash

			./build/library/examples/default_allocator/default_allocator

	.. tab-item:: Windows
		:sync: windows

		For a Visual Studio shared build the executable is placed beside
		the DLL. Some console programs wait for a key press before exiting.

		.. code-block:: powershell

			.\build\library\Release\default_allocator.exe

The expected final message is ``Processed 1024 values using the runtime
default allocator.`` Change the target name to build a different example,
or omit ``--target default_allocator`` to build them all.

Allocation and data movement
----------------------------

:example:`default_allocator`
	Two kernels initialize and transform data using the runtime default
	allocator. Trace the scratch offset span from creation through the
	second kernel. Compare the explicit allocation in
	:doc:`/tutorials/first-kernel`.

:example:`customized_allocator`
	A derived device allocator tracks allocations and deallocations while
	a sequence of arrays replaces the previous contents. The outstanding
	total should return to zero. Compare the peak with the final count.

:example:`scratch_arena`
	The first pass processes 1,024 values and the second processes 512.
	The program prints the arena capacity before and after the smaller
	workload. Both are 8,703 bytes, including 511 bytes reserved for
	the 512-byte alignment of the index buffer.
	See :doc:`/tutorials/scratch` for a smaller exercise.

:example:`pinned_memory`
	Compares pageable and pinned memory transfers with ``ScopedTimer``.
	The largest buffer contains 128 × 1,024 × 1,024 integers. Allow
	512 MiB each for the pageable host vector, the pinned host array
	and the device array with four-byte integers. Read the timing scope
	before comparing the reported values.

:example:`random_access`
	Compares sequential and shuffled access patterns with three- and
	four-component floating-point elements. The working set grows between
	trials. Inspect the index order and the allocation sizes before drawing
	conclusions about layout.

.. note::

	The folder is ``random_access``. The CMake target and executable are
	currently spelled ``ramdom_access``. Use this spelling when building.

	.. code-block:: text

		cmake --build build/library --config Release --target ramdom_access

.. _inspect-graph:

Inspect a CUDA graph
--------------------

:example:`graph` uploads and scales two vectors independently. The add
kernel waits for both branches. Its output feeds a vector download and
a reduction. Only the scalar download depends on the reduction.

After enabling examples, build the target in the library build directory.

.. code-block:: text

	cmake --build build/library --config Release --target graph

.. tab-set::

	.. tab-item:: Windows
		:sync: windows

		.. code-block:: powershell

			.\build\library\Release\graph.exe

	.. tab-item:: Linux
		:sync: linux

		.. code-block:: bash

			./build/library/examples/graph/graph

The program checks all 256 elements and their sum after each recording.
It prints the path to ``graph.dot``, replacing that file in the working
directory. Open it in a Graphviz viewer and follow the two edges leaving
``Vector Add``. The graph has eight named nodes and seven edges.

The first submission instantiates the graph. Each of ten subsequent
recordings changes the scale of A and runs once followed by 100 replays.
Expect 10 updates and 1,000 replays if every update succeeds. If CUDA
requires a new executable, the :doc:`graph statistics </api/graphs>`
show one more instantiation and one fewer update. See
:doc:`/tutorials/graph` for a smaller example of recording and replay.

Images and rendering
--------------------

:example:`customized_pixel_type`
	Maps custom C++ pixel structs to Nucleus formats, writes through
	surfaces and transfers the images to host arrays. Check how each
	struct's layout matches its declared format before adapting it.

:example:`julia_set`
	Animates a Julia set by varying a parameter each frame. Compare the
	one-dimensional launch and window update with the two-dimensional
	:doc:`headless renderer </tutorials/julia>`.

:example:`dynamic_texture`
	Updates an image through a surface, then samples it in a separate
	rendering kernel on the same stream. Follow the conversion from an
	unsigned-byte image to a floating-point texture view.

:example:`multi_gpu`
	Uses separate devices, allocations and streams. It requires at least
	two visible CUDA GPUs. Review :doc:`devices` before extending it.

The windowed ``julia_set``, ``dynamic_texture`` and ``multi_gpu`` targets
are enabled only by the MSVC build. The other eight targets are included
in both the Linux and Windows example builds.

.. _silicon-28:

Silicon-28
~~~~~~~~~~

:example:`silicon` renders the rotating atom on the :doc:`home page </index>`
with five CUDA kernels on one stream. After enabling the examples as
shown above, build the target from the repository root.

.. code-block:: text

	cmake --build build/library --config Release --target silicon

.. tab-set::

	.. tab-item:: Windows
		:sync: windows

		With the default Visual Studio shared build, run the executable
		without arguments to open the live preview. Close the window to
		exit. Pass a frame number to render a still without opening a window.

		.. code-block:: powershell

			.\build\library\Release\silicon.exe
			.\build\library\Release\silicon.exe 60

	.. tab-item:: Linux
		:sync: linux

		The Linux executable runs without a display. Omit the frame number
		to save the first frame, or pass a frame number to select a pose.

		.. code-block:: bash

			./build/library/examples/silicon/silicon 60

Frame 60 shows the scene two seconds into the loop. Look for
``silicon.ppm`` in the current directory. Each invocation that writes a
still replaces that file. The RGB image is 1,536 × 768 pixels.

.. dropdown:: Preview the animation and change the orbits

	.. raw:: html

		<div class="atom atom-player">
			<img src="../_static/silicon.webp" width="1536" height="768"
				alt="Fourteen luminous trails on three intersecting ellipses surround the silicon-28 nucleus.">
		</div>

	The :source:`WebGL 2 preview <docs/_static/silicon.js>` shares the CUDA
	example's 12-second cycle. The nucleus contains 14 orange protons and
	14 blue neutrons. The three paths echo the Nucleus logo and illustrate
	the electron counts of a neutral silicon atom. Real electrons occupy
	quantum states.

	.. list-table::
		:header-rows: 1
		:widths: 23 20 29 28

		* - Shell
		  - Electrons
		  - Trail color
		  - Turns per loop
		* - Inner
		  - 2
		  - Gold
		  - 3
		* - Middle
		  - 8
		  - Ice blue
		  - 2 in reverse
		* - Outer
		  - 4
		  - Teal
		  - 1

	In :source:`examples/silicon/scene.cuh`, each entry in ``orbits`` sets the
	electron count, semi-major axis, eccentricity, two orientation angles,
	signed turns per loop, starting phase and color. Angles are in radians.

	.. literalinclude:: ../../examples/silicon/scene.cuh
		:language: cuda
		:start-at: constexpr float outer
		:end-at: };

	For the animation, Kepler's equation makes each light speed up as it
	approaches the nucleus and slow down as it moves away. For a path with
	``n`` turns per loop, the semi-major axis is ``outer * abs(n)^(-2/3)``.
	This keeps all three periods consistent with the same central force in
	the classical model.

	Try changing the middle shell's turn count from ``-2`` to ``2``. Rebuild,
	render frame 60 and compare the direction of the blue trails. Keep the
	turns integral to close the loop. Frames 0 and 360 describe the same pose,
	so the movie contains frames 0 through 359.

.. dropdown:: Follow a frame through the GPU

	:source:`examples/silicon/main.cu` allocates storage once. Each call to
	``draw`` submits the following operations to the same stream.

	.. literalinclude:: ../../examples/silicon/main.cu
		:language: cuda
		:start-at: stream.launch(draw_nucleus
		:end-at: stream.copy(frame
		:dedent: 2

	#. **Trace the nucleus.** Each pixel starts with the background haze and
	   circuit traces. Near the center, an orthographic ray tests 28 spheres.
	   A ``float4`` in ``ns::Array2D`` stores the radiance in its first three
	   components and the nearest surface depth in its fourth.
	#. **Draw the trails.** Each of the 14 moving lights uses 32,768 samples.
	   A sample behind a sphere contributes no light at that pixel. Visible
	   samples use ``atomicAdd`` so overlapping trails add their intensities.
	#. **Add dust.** A deterministic seed gives each speck a stable position
	   and brightness. Objects further from the focal plane spread their light
	   over more pixels.
	#. **Downsample.** A surface writes the average light in each 4 × 4 tile
	   into a 384 × 192 ``ns::Image2D<float4>``.
	#. **Develop the image.** A texture reads that same image with linear
	   filtering. The kernel adds a soft glow to the sharp scene, compresses
	   the highlights and writes one BGRA pixel per thread.

	The order of the launches makes the surface writes visible to the later
	texture reads. The host receives only finished pixels. The final
	``sync()`` completes the copy before the window or encoder reads the vector.
	See :doc:`/tutorials/images` for a smaller exercise using the same image types.

.. dropdown:: Export a loop with FFmpeg

	The ``--render`` option writes 360 raw BGRA frames to standard output.
	Open a shell in the directory containing the executable and pipe the frames
	directly to FFmpeg with the ``libx264`` encoder.

	.. tab-set::

		.. tab-item:: Windows
			:sync: windows

			Use Command Prompt (``cmd.exe``) for the binary pipe.

			.. code-block:: text

				silicon.exe --render | ffmpeg -f rawvideo -pixel_format bgra -video_size 1536x768 -framerate 30 -i pipe:0 ^
				    -vf scale=1152:576:flags=lanczos:out_color_matrix=bt709 ^
				    -colorspace bt709 -color_primaries bt709 -color_trc bt709 ^
				    -c:v libx264 -crf 24 -preset slow -pix_fmt yuv420p -movflags +faststart silicon.mp4

		.. tab-item:: Linux
			:sync: linux

			.. code-block:: bash

				./silicon --render | ffmpeg -f rawvideo -pixel_format bgra -video_size 1536x768 -framerate 30 -i pipe:0 \
				    -vf scale=1152:576:flags=lanczos:out_color_matrix=bt709 \
				    -colorspace bt709 -color_primaries bt709 -color_trc bt709 \
				    -c:v libx264 -crf 24 -preset slow -pix_fmt yuv420p -movflags +faststart silicon.mp4

	The resulting ``silicon.mp4`` is a 12-second loop at 30 fps, scaled to
	1,152 × 576. Set your video player to repeat.

	For a site that accepts images only, use FFmpeg to convert the video to
	an animated WebP that repeats indefinitely.

	.. code-block:: text

		ffmpeg -i silicon.mp4 -vf "fps=25,scale=768:384:flags=lanczos" -c:v libwebp_anim -quality 76 -loop 0 silicon-loop.webp

Find a focused test
-------------------

When you need to check edge cases, start with a test that exercises
the operation in isolation.

* :source:`tests/test_stream.cu` covers transfer paths and stream operations.
* :source:`tests/test_dev_mdspan.cu` checks shape conversion, mappings and strides.
* :source:`tests/test_graph.cu` checks parameter changes, dependencies and replay.
* :source:`tests/test_memory_pool.cpp` exercises stream-ordered allocations.
* :source:`tests/test_texture.cu` and :source:`tests/test_surface.cu` exercise image access.

Enable ``NUCLEUS_BUILD_TESTS`` to build the suite and follow the
:doc:`test commands <installation>`. The project registers a single
``nucleus-tests`` test with CTest. The tutorial project registers each
program separately.
