Runtime and devices
===================

See :header:`runtime.h`, :header:`device.h`, :header:`version.h` and
:header:`logger.h`. For selection and multiple GPUs, see :doc:`/guide/devices`.

Device discovery
----------------

.. cpp:class:: ns::Runtime

	The runtime owns a list of CUDA devices and a shared default device
	allocator. The singleton is initialized on first use. Use the static
	accessors to borrow devices.

	.. cpp:function:: static const std::vector<Device *> &devices()

		Return the visible device list. Use its size before indexing.
		CUDA initialization failures can raise ``ns::ErrorCode``.

	.. cpp:function:: static Device *device(size_t index)

		Return the borrowed pointer at a zero-based index. An index
		outside the visible list is invalid.

	.. cpp:function:: static std::shared_ptr<DeviceAllocator> default_allocator()

		Return a copy of the current shared allocator. It initially refers
		to device 0's allocator when a device is available.

	.. cpp:function:: static void set_default_allocator(std::shared_ptr<DeviceAllocator> alloc)

		Set the allocator used for subsequent default allocations. Existing
		owners retain the allocator that supplied their memory.

Device selection
----------------

.. cpp:class:: ns::Device

	A runtime-owned GPU. Obtain it from ``Runtime``. Its default stream
	and allocator belong to this device.

	.. cpp:function:: int id() const

		Return the CUDA ordinal.

	.. cpp:function:: void set_current() const

		Select this device for the calling CPU thread. Use before
		interleaving Nucleus and native CUDA operations.

	.. cpp:function:: ErrorCode init() noexcept

		Select the device and initialize its context. Return the CUDA
		status code. Zero means success.

	.. cpp:function:: const cudaDeviceProp *properties() const

		Return the cached CUDA property record. Include the CUDA runtime
		definitions to inspect fields such as ``major`` and ``minor``.

	.. cpp:function:: size_t free_memory_size() const

		Query free device memory in bytes at the time of the call.

	.. cpp:function:: template<typename Type> Type *get_symbol_address(Type *symbol) const

		Make this device current and return a non-owning pointer to its
		instance of a ``__device__`` or ``__constant__`` symbol. Pass an
		array by name or a scalar by address. The pointer retains its
		element type and still refers to this GPU after a device switch.
		Include :header:`launch_utils.cuh` in a CUDA translation unit.

		Use the returned pointer only in host code, for example with
		``cudaMemcpyAsync`` or ``cudaPointerGetAttributes``. Do not dereference
		it on the host or use it in device code.

		You can pass the pointer to ``Stream::copy`` even on another GPU's
		default stream. Both buffers must have the same trivially copyable
		element type because element-wise conversion runs a kernel.
		Pass the original symbol to ``Stream::memcpy_to_symbol`` and
		``Stream::memcpy_from_symbol``.

	.. cpp:function:: Stream &default_stream()

		Borrow this device's wrapper around the default CUDA stream.
		Use ``auto &`` to retain the reference.

	.. cpp:function:: std::shared_ptr<DeviceAllocator> default_allocator()

		Return this specific device's allocator. Changing the process
		default does not replace the per-device allocator.

	.. cpp:function:: void sync() const

		Wait on the host for earlier work across the whole device.
		For a narrower dependency use :doc:`streams`.

In a CUDA file, ``occupancy_max_active_blocks_per_multiprocessor(func,
block_size, dynamic_bytes)`` queries the active-block limit for a kernel,
threads per block and dynamic shared memory per block. Include
:header:`launch_utils.cuh`. Use timed events to measure execution time
separately.

Versions and errors
-------------------

.. cpp:struct:: ns::Version

	The ``major``, ``minor`` and ``patch`` fields are integers. Versions
	compare in that order. ``ns::VERSION`` is the compile-time Nucleus
	version from the generated header.

.. list-table::
	:header-rows: 1
	:widths: 50 50

	* - Static call
	  - Result
	* - ``Runtime::version()``
	  - CUDA runtime version.
	* - ``Runtime::driver_version()``
	  - CUDA version reported by the driver.
	* - ``Runtime::get_last_error()``
	  - Last CUDA error for this thread, clearing that state.
	* - ``Runtime::get_error_name(code)``
	  - Symbolic CUDA error name.
	* - ``Runtime::get_error_string(code)``
	  - Explanation of the error code.

``ns::ErrorCode`` is an alias for ``int``. Look for failures at submission
and synchronization. See :doc:`/guide/debugging` for a catch block.

Logging
-------

.. cpp:class:: ns::Logger

	Use ``Logger::instance()->register_callback(callback)`` to replace
	the built-in sink. A callback receives file, line, function name,
	``Logger::Level`` and the formatted message. Pass an empty callback
	to restore the default sink.

The logging macros include ``NS_INFO_LOG``, ``NS_WARNING_LOG``,
``NS_ERROR_LOG``, ``NS_ASSERT_LOG`` and ``NS_DEBUG_LOG``.
They accept a printf-style format string and arguments. For example,
``NS_INFO_LOG("Device %d", device->id())`` records an ordinal.

``NS_ASSERT`` expands to a host assertion and is disabled in device
compilation. A host build with ``NDEBUG`` also disables the standard
assertion. A kernel still needs explicit index guards.
