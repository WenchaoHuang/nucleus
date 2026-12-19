Arrays and views
================

Arrays own linear storage. Spans borrow an address and describe the
elements accessible through it. Construct the owner on the host, pass
a view to the kernel by value and keep the owner alive through the
last operation using the view.

One-dimensional arrays
----------------------

:header:`array.h` · :doc:`/tutorials/first-kernel`

.. cpp:class:: template<typename T> ns::Array

	A move-only owner for a contiguous allocation of ``T``. A count-only
	constructor uses the runtime default allocator. Supply an explicit
	allocator to choose the device or to own pinned host memory.

	.. cpp:function:: explicit Array(size_t count)

		Allocate storage for ``count`` elements. Initialize the contents
		with a copy, a kernel or a fill before reading.

	.. cpp:function:: explicit Array(std::shared_ptr<Allocator> allocator, size_t count = 0)

		Retain the allocator. A zero count needs no backing allocation.

	.. cpp:function:: void reallocate(std::shared_ptr<Allocator> allocator, size_t count)

		Replace the allocation if the allocator or count changes. The new
		storage does not preserve old elements. ``reallocate(count)`` uses
		the **runtime default allocator**, even after explicit construction.

	.. cpp:function:: void release() noexcept

		Release the allocation, reset the count and drop the allocator.
		Do this only after the last queued use is ordered before release.

.. list-table::
	:header-rows: 1
	:widths: 36 64

	* - Expression
	  - Result
	* - ``a.size()``, ``a.size_bytes()``
	  - Element count and byte count.
	* - ``a.data()``
	  - Pointer to the first element. Accessibility depends on the allocator.
	* - ``a.span()``, ``a.cspan()``
	  - A whole-buffer view, mutable for a mutable owner or read-only through ``cspan()``.
	* - ``a.span<8>()``
	  - A fixed-extent view of the first eight values. Requires at least eight elements.
	* - ``a.subspan(3, 5)``
	  - Five elements starting at index 3.
	* - ``a.csubspan(3)``
	  - Read-only view from index 3 to the end.
	* - ``a.subspan<5>(3)``
	  - A five-element view with the length in its type.

After moving an owner, existing views still point into the original
allocation. Its **new** owner must keep it alive. Reallocation and release
can invalidate every borrowed address. The array's indexing operators
do not perform an implicit device-to-host transfer.

Host and device spans
---------------------

:header:`span.h` · :header:`device_span.h` · :doc:`/tutorials/copies`

.. cpp:type:: template<typename T, size_t Extent = std::dynamic_extent> ns::Span

	A host view with a ``std::span`` interface. Mutable views use
	``std::span`` directly. A const-element adapter also accepts a
	temporary initializer list for dynamic extent. Such a list typically
	lives only until the end of the full expression. Use persistent host
	storage for an asynchronous operation.

.. cpp:class:: template<typename T, size_t Extent = dynamic_extent> ns::dev::Span

	A contiguous view for kernels. Dynamic extent stores the length in the
	view. A fixed extent carries the length in its type. Use ``first(n)``,
	``last(n)`` and ``subspan(offset, count)`` for dynamic subranges.

.. code-block:: cuda

	ns::Array<float> values(device->default_allocator(), 64);
	dev::Span<float, 16> prefix = values.span<16>();
	dev::Span<const float> suffix = values.cspan().last(16);
	auto middle = values.subspan(16, 32);

``dev::Span<const float>`` protects the elements from writes through
that view. Prefer it for kernel inputs. Use ``ns::as_bytes(values.cspan())``
for a read-only byte view. For a writable byte view, store a mutable
span in a variable first and pass it to ``ns::as_writable_bytes``.

``ns::span_cast<U>(span)`` checks binary compatibility and preserves
constness and static extents. It reinterprets storage without numerical conversion.
For a numerical type change use a conversion kernel.

Packed matrices and volumes
---------------------------

:header:`array_2d.h` · :header:`array_3d.h` · :header:`device_mdspan.h`

.. cpp:class:: template<typename T> ns::Array2D

	Own a packed grid constructed with ``(width, height)`` or
	``(allocator, width, height)``. A view has axes ``(y, x)``.

.. cpp:class:: template<typename T> ns::Array3D

	Own a packed volume constructed with ``(width, height, depth)``,
	optionally preceded by an allocator. A view has axes ``(z, y, x)``.

.. cpp:class:: template<typename T, size_t Width = dynamic_extent, size_t Height = dynamic_extent> ns::dev::Span2D

	Borrow a packed grid. ``view[y]`` returns a row of type
	``dev::Span<T, Width>``. The row pitch is ``width() * sizeof(T)`` bytes.

.. cpp:class:: template<typename T, size_t Width = dynamic_extent, size_t Height = dynamic_extent, size_t Depth = dynamic_extent> ns::dev::Span3D

	Borrow a packed volume. ``view[z]`` returns a
	``dev::Span2D<T, Width, Height>`` slice, and ``view[z][y]`` returns a row.

Each dimension defaults to ``ns::dynamic_extent``, also spelled ``ns::dyn``.
Supply just the dynamic sizes or all sizes in width, height, depth order.
The view stores only the dynamic sizes. Each dimension must fit in
``uint32_t``, and supplied sizes must match any fixed extents.

.. code-block:: cuda

	ns::Array3D<int> storage(device->default_allocator(), 5, 3, 2);
	int *data = storage.data();
	dev::Span2D<int, 5, 3> plane(data);
	dev::Span2D<int, 5> fixed_width(data, 3);
	dev::Span2D<int, ns::dyn, 3> fixed_height(data, 5);
	dev::Span3D<int, ns::dyn, 3> volume(data, 5, 2);
	auto input = storage.cspan<5, 3, 2>();
	auto row = input[1][2];  // dev::Span<const int, 5>

Use ``static_width``, ``static_height`` and, for volumes, ``static_depth``
to query the template dimensions. ``static_extent(d)`` follows index order,
so ``plane.static_extent(0)`` is 3 and ``plane.static_extent(1)`` is 5.
Converting a dynamic dimension to a fixed one requires explicit construction.
Conflicting fixed extents are rejected at compile time.

.. list-table::
	:header-rows: 1

	* - Allocation
	  - Extents
	  - Strides in elements
	  - Kernel indexing
	* - ``Array2D<int>(6, 4)``
	  - ``{4, 6}``
	  - ``{6, 1}``
	  - ``v(y, x)``
	* - ``Array3D<int>(6, 4, 2)``
	  - ``{2, 4, 6}``
	  - ``{24, 6, 1}``
	  - ``v(z, y, x)``

``span()`` and ``cspan()`` expose packed views of the entire array.
Any static extents must match the array's current shape. ``mdspan()`` exposes
a general row-major view with dynamic ``size_t`` extents. ``reshape``
changes the dimensions while preserving the total element count and
allocation. Old views keep the shape captured at construction.
``resize`` can replace storage. Use the allocator overload when device
selection matters. ``release_array()`` transfers ownership to a flat
``Array<T>`` and clears the old shape.

Rectangular and volume subspans
-------------------------------

Use ``subspan(x, y, width, height)`` for a rectangle or
``subspan(x, y, z, width, height, depth)`` for a box. These operations
are available on packed spans, their owning arrays and strided
two- and three-dimensional ``MDSpan`` views. Each origin is relative
to the current view. The region must fit within that view.

.. code-block:: cuda

	ns::Array3D<int> grid(device->default_allocator(), 6, 4, 3);
	auto tile = grid[0].subspan(1, 1, 3, 2);
	auto fixed = grid[0].subspan<3, 2>(1, 1);
	auto box = grid.csubspan<3, ns::dyn, 2>(1, 1, 0, 2);
	auto tail = box.subspan(1, 0, 1);

The template dimensions use width, height, depth order. Pass the dynamic
sizes in that order or supply all sizes, matching any fixed dimensions.
An omitted dynamic size or a size of ``ns::dyn`` extends to the corresponding
edge. Here ``box`` is 3 × 2 × 2 and ``tail`` is 2 × 2 × 1.

The returned ``MDSpan`` uses ``LayoutStride`` and retains the parent strides
and element qualifications. Both ``tile`` and ``fixed`` have a row stride of
6 elements. In a kernel, ``tile(y, x)`` refers to ``grid[0]`` at row
``y + 1``, column ``x + 1``. A const array or ``csubspan()`` gives read-only
access. See :doc:`/tutorials/strides` for a kernel and a pitched copy.

.. _mdspan-reference:

MDSpan, extents and layouts
---------------------------

:header:`device_mdspan.h` · :doc:`/tutorials/strides`

.. cpp:class:: template<typename Index, size_t... Values> ns::dev::Extents

	A shape with compile-time and runtime dimensions. Use
	``ns::dynamic_extent`` where an extent will be supplied at runtime.
	``dev::DExtents<Index, Rank>`` makes all dimensions dynamic.

.. cpp:class:: template<typename T, typename Shape, typename Layout = LayoutRight, typename Accessor = DefaultAccessor<T>> ns::dev::MDSpan

	A non-owning view combining a data handle, layout mapping and accessor.
	The default accessor addresses a typed pointer. Use ``operator()``
	for portable multi-index access in C++20.

.. code-block:: cuda

	using Fixed = dev::Extents<size_t, 2, 3>;
	using Mixed = dev::Extents<size_t, ns::dynamic_extent, 3>;
	using Dynamic = dev::DExtents<size_t, 2>;

	ns::Array<int> storage(device->default_allocator(), 12);
	dev::MDSpan<int, Fixed> fixed(storage.data());
	dev::MDSpan<int, Mixed> rows(storage.data(), 4);
	dev::MDSpan<int, Dynamic> table(storage.data(), 4, 3);

``fixed`` uses six elements, while ``rows`` and ``table`` use all twelve.
These views alias the same storage. Writing through one affects the
others. Use ``rank()`` and ``rank_dynamic()`` to inspect the shape type,
``extent(d)`` to query an axis and ``stride(d)`` to find its step.

.. list-table::
	:header-rows: 1

	* - Layout for shape ``(2, 3)``
	  - Strides
	  - Offset for ``(1, 2)``
	  - Required elements
	* - ``dev::LayoutRight``
	  - ``{3, 1}``
	  - 5
	  - 6
	* - ``dev::LayoutLeft``
	  - ``{1, 2}``
	  - 5
	  - 6
	* - ``dev::LayoutStride`` with row padding
	  - ``{5, 1}``
	  - 7
	  - 8

``LayoutRight`` makes the last axis contiguous. ``LayoutLeft`` makes
the first contiguous. For ``LayoutStride`` supply positive element
strides that map distinct index tuples to distinct offsets. Convert
a byte pitch to a row stride by dividing by the element size when the
division is exact.

``size()`` is the product of extents. ``mapping().required_span_size()``
includes gaps between the first and last reachable elements.
``is_exhaustive()`` tells whether the mapping covers the whole range.
Use ``stream.copy(dst, src)`` and ``stream.fill(tile, value)`` directly
on device views. Both operations respect the mapping and accessor.
For a padded host buffer see :ref:`pitched-copies`.
