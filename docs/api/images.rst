Images and sampling
===================

Image classes share CUDA array storage. A transfer position identifies
where a copy starts. A texture binds a sampling policy to image storage,
and a surface exposes pixel reads and writes. For a complete program,
see :doc:`/tutorials/images`.

Choose a storage family
-----------------------

See :header:`image.h`, :header:`image_1d.h`, :header:`image_2d.h`,
:header:`image_3d.h` and :header:`image_cube.h`.

.. list-table::
	:header-rows: 1
	:widths: 43 57

	* - Image
	  - Size arguments after an optional allocator
	* - ``Image1D<T>``
	  - ``width``
	* - ``Image2D<T>``
	  - ``width, height``
	* - ``Image3D<T>``
	  - ``width, height, depth``
	* - ``ImageCube<T>``
	  - ``width`` of each square face
	* - ``Image1DLayered<T>``
	  - ``width, num_layers``
	* - ``Image2DLayered<T>``
	  - ``width, height, num_layers``
	* - ``ImageCubeLayered<T>``
	  - ``width, num_layers``

A typed image uses ``format_of_v<T>``. A ``void`` specialization
takes an explicit format before the dimensions. Both of these examples
allocate one floating-point component per pixel.

.. code-block:: cpp

	ns::Image2D<float> typed(allocator, 64, 32);
	ns::Image2D<void> dynamic(allocator, ns::Format::Float, 64, 32);
	auto shared = typed;

The third line shares the first allocation. For an independent duplicate,
allocate another image and issue an image-to-image copy. Query ``empty()``,
``format()``, ``width()`` and the dimension-specific accessors such as
``height()``, ``depth()`` and ``num_layers()``.

Transfer positions
------------------

:header:`image_ptr.h` · :header:`stream.h`

.. cpp:struct:: template<typename T> ns::ImagePtr

	A non-owning CUDA array handle and a three-component position. Obtain
	a writable position from ``image.data()`` and a read-only one from
	``image.cdata()``. Keep the underlying image alive during the copy.

	.. cpp:function:: constexpr ImagePtr offset(ulonglong x, ulonglong y = 0, ulonglong z = 0) const noexcept

		Return a position shifted relative to the current one. The original
		position is unchanged. Offsets along x are in pixels. Use y for rows
		and z for slices in a volume.

``operator+`` and ``operator+=`` also accept a scalar x displacement or
two- and three-component offsets. A mutable position can be converted
to a const position without changing its coordinates. A position carries
no copy extent. Keep the origin and requested region inside the allocation.

.. code-block:: cuda

	ns::Image2D<float> src(allocator, 64, 32);
	ns::Image2D<float> dst(allocator, 64, 32);
	std::vector<float> input(64 * 32, 1.0f);
	std::vector<float> output(8 * 4);

	stream.memcpy_2d(src.data(), input.data(), 64 * sizeof(float), 64, 32);
	stream.memcpy_2d(dst.data(), src.cdata().offset(4, 2), 8, 4);
	stream.memcpy_2d(output.data(), 8 * sizeof(float), dst.cdata(), 8, 4);
	stream.sync();

This sequence uploads the full source, copies eight columns and four
rows from ``(4, 2)`` into the destination origin and downloads just that
region. A linear endpoint supplies the **byte pitch of its own rows**.
An image endpoint supplies its position. The width is a pixel count.

* Linear to linear uses both linear pitches.
* Linear to image uses the source pitch.
* Image to linear uses the destination pitch.
* Image to image uses no linear pitch.

For a volume, add a slice height after each linear pitch and a final
copy depth. See :doc:`streams` for a worked example of the units.

Samplers and textures
---------------------

:header:`sampler.h` · :header:`texture.h` · :header:`device_texture.h`

.. cpp:struct:: ns::Sampler

	Sampling state supplied when a texture is created. Configure the
	sampler before constructing the texture. Access the stored policy
	using ``texture.sampler()``.

.. list-table::
	:header-rows: 1
	:widths: 37 22 41

	* - Field
	  - Default
	  - Purpose
	* - ``address_mode[3]``
	  - ``Wrap``
	  - Per-axis boundary behavior. Other choices are ``Clamp``, ``Mirror`` and ``Border``.
	* - ``filter_mode``
	  - ``Linear``
	  - Use ``Nearest`` for point sampling and integer element reads.
	* - ``normalized_coords``
	  - ``true``
	  - Divide pixel-center coordinates by the corresponding dimension.
	* - ``s_rgb``
	  - ``true``
	  - Set to false when reading numerical data in linear space.
	* - ``mipmap_filter_mode``
	  - ``Linear``
	  - Choose filtering between levels for mipmapped textures.
	* - ``max_anisotropy``
	  - 1
	  - Control anisotropic sampling for compatible resources.

Construct ``ns::Texture2D<float> texture(image, sampler)`` and pass
``texture.accessor()`` to a ``dev::Tex2D<float>`` kernel argument.
On the device, call ``fetch(u, v)``. Use ``fetch(u, v, layer)`` for
a 2D layered texture. A cube texture takes a direction vector's x,
y and z components.

A texture can expose compatible integer storage through a normalized
float view. For example, :example:`dynamic_texture` binds an unsigned
byte image as ``Texture2D<float>``. The converting constructor requires
the same component count, float destination components and a supported
source type. It excludes 32-bit integer components.

Surfaces
--------

:header:`surface.h` · :header:`device_surface.h`

.. cpp:class:: template<typename T> ns::Surface2D

	Bind an ``Image2D<T>`` at construction or with ``bind(image)``.
	An accessor from a mutable surface allows writes. A const surface
	supplies a read-only accessor. Keep the surface alive while its
	accessor is in use.

Device access uses integer coordinates. ``s.read(x, y)`` reads one
pixel. ``s.write(value, x, y)`` writes it. The wrapper converts x into a
byte offset for CUDA. A 3D surface adds z. Use separate kernel launches
when sampling data written through a surface, with a stream or event
dependency between the write and the read.

Mip levels and formats
----------------------

Append ``Lod`` to the image family name and pass the number of levels
last. A typed level view shares the corresponding storage. Populate the
levels you plan to read. Allocating levels alone does not generate
downsampled images.

.. code-block:: cpp

	ns::Image2DLod<float> pyramid(allocator, 64, 32, 4);
	auto level = pyramid.level(1);
	ns::Surface2D<float> level_surface(level);
	ns::Sampler sampler;
	sampler.s_rgb = false;
	ns::Texture2DLod<float> texture(pyramid, sampler);

The selected level is 32 × 16. Write it before sampling it in a later
kernel. ``dev::Tex2DLod<float>::fetch(u, v, lod)`` accepts a floating-point
level. For layered mipmapped textures pass the layer before the level.

:header:`format.h` defines one-, two- and four-component formats for
signed and unsigned bytes, 16-bit integers, 32-bit integers and floats.
``format_of_v<T>`` gives the storage format of a C++ pixel type.
``format_info<F>`` describes the corresponding type, component type and count.
For a custom pixel type, specialize ``ns::format_of<T>`` as shown in
:example:`customized_pixel_type`.
For a packed three-byte RGB output that needs no sampling, use a linear
array as in :doc:`/tutorials/julia`.
