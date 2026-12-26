Installation
============

Build Nucleus from a checkout, install it under ``build/install``, then compile
the tutorials as a separate CMake project. This layout lets you test the same
package that your own application will use. If the library belongs inside a
larger source tree, skip to :ref:`embed-nucleus`.

Check your tools
----------------

Nucleus requires CMake 3.25.2 or newer, CUDA Toolkit 12.0 or newer and a
compatible C++20 host compiler. CMake 3.25.2 added CUDA C++20 support for
NVCC 12.0 and later. The examples use Git and an NVIDIA GPU visible to the
CUDA driver.

.. code-block:: text

	cmake --version
	nvcc --version
	nvidia-smi

Check the **compiler** version with ``nvcc``. The CUDA version in the driver
display can differ from the toolkit selected for a build. On Windows, install
the Visual Studio C++ workload and CUDA's Visual Studio integration. On Linux,
make sure the host compiler and ``nvcc`` are both on your path.

.. note::

	The commands use ``-DCMAKE_CUDA_ARCHITECTURES=89`` for a GPU with compute
	capability 8.9. Replace ``89`` in **both** builds with the target for your
	GPU. Run ``nvidia-smi --query-gpu=name,compute_cap --format=csv`` to
	check the device. Consult `CMake's architecture setting
	<https://cmake.org/cmake/help/latest/variable/CMAKE_CUDA_ARCHITECTURES.html>`_
	when building for several GPU models.

Build and install the library
-----------------------------

Start in a directory where you can create a checkout. If you already have
one, start in the Nucleus repository root and skip the first two commands.

.. tab-set::

	.. tab-item:: Linux
		:sync: linux

		.. code-block:: bash

			git clone https://github.com/WenchaoHuang/nucleus.git
			cd nucleus
			cmake -S . -B build/library \
			    -DCMAKE_BUILD_TYPE=Release \
			    -DCMAKE_CUDA_ARCHITECTURES=89
			cmake --build build/library --parallel
			cmake --install build/library --prefix "$PWD/build/install"

	.. tab-item:: Windows
		:sync: windows

		Use PowerShell with Visual Studio 2022. If several toolkits are
		installed, append a toolset selection such as ``-T "cuda=13.2"`` to
		both configure commands.

		.. code-block:: powershell

			git clone https://github.com/WenchaoHuang/nucleus.git
			Set-Location nucleus
			cmake -S . -B build/library `
			    -G "Visual Studio 17 2022" `
			    -A x64 `
			    -DCMAKE_CUDA_ARCHITECTURES=89
			cmake --build build/library --config Release --parallel
			cmake --install build/library --config Release --prefix "$PWD/build/install"

The install tree contains ``include/nucleus/`` with the public headers and the
generated ``nucleus_export.h`` and ``nucleus_version.h``. Look under ``lib``
or ``lib64`` for the library and ``cmake/Nucleus/NucleusConfig.cmake``.
A Windows shared build also installs ``bin/nucleus.dll``.

.. _build-tutorials:

Configure the tutorials
-----------------------

Stay at the root of the Nucleus checkout. The source directory
``docs/tutorials/code`` contains a standalone :download:`CMakeLists.txt
<../tutorials/code/CMakeLists.txt>` and eight CUDA programs. You can also
`download the project <../nucleus-tutorials.zip>`_, unpack it and pass the
unpacked directory to ``-S``. The archive requires an installed Nucleus package.

.. tab-set::

	.. tab-item:: Linux
		:sync: linux

		.. code-block:: bash

			cmake -S docs/tutorials/code -B build/tutorials \
			    -DCMAKE_BUILD_TYPE=Release \
			    -DCMAKE_PREFIX_PATH="$PWD/build/install" \
			    -DCMAKE_CUDA_ARCHITECTURES=89
			cmake --build build/tutorials --target first_kernel --parallel
			./build/tutorials/first_kernel

	.. tab-item:: Windows
		:sync: windows

		.. code-block:: powershell

			cmake -S docs/tutorials/code -B build/tutorials `
			    -G "Visual Studio 17 2022" `
			    -A x64 `
			    "-DCMAKE_PREFIX_PATH=$PWD/build/install" `
			    -DCMAKE_CUDA_ARCHITECTURES=89
			cmake --build build/tutorials --config Release `
			    --target first_kernel --parallel
			$env:PATH = "$PWD\build\install\bin;$env:PATH"
			.\build\tutorials\Release\first_kernel.exe

		Keep this PowerShell session open for later lessons. In a new
		session set the path again so Windows can load ``nucleus.dll``.
		The CUDA runtime DLL must also be on the search path.

The program checks every value on the CPU. After the device log, look for
the following line. The last result, ``2005``, comes from the partial block
at the end of the grid.

.. code-block:: text

	Checked 1003 values, first = 1, last = 2005

Continue to :doc:`/tutorials/first-kernel` for a line-by-line walkthrough,
or :doc:`/tutorials/index` to build and test all eight targets.

Link your own program
---------------------

Create a separate application directory. Copy
:download:`first_kernel.cu <../tutorials/code/first_kernel.cu>` into it as
``main.cu``, then save this file as ``CMakeLists.txt`` alongside it.

.. code-block:: cmake

	# CMake 3.25.2 added support for CUDA_STANDARD 20 with NVCC 12.0 and newer.
	cmake_minimum_required(VERSION 3.25.2)
	project(MyApp LANGUAGES CXX CUDA)

	find_package(Nucleus CONFIG REQUIRED)
	set(CMAKE_CUDA_STANDARD 20)
	set(CMAKE_CUDA_STANDARD_REQUIRED ON)
	get_target_property(CMAKE_CUDA_RUNTIME_LIBRARY Nucleus::nucleus CUDA_RUNTIME_LIBRARY)

	add_executable(my_app main.cu)
	target_link_libraries(my_app PRIVATE Nucleus::nucleus)

Set ``CMAKE_PREFIX_PATH`` to the **absolute install prefix** from the previous
step when configuring the application. You can also set ``Nucleus_DIR``
directly to the directory containing ``NucleusConfig.cmake``. The exported
target supplies the public include directories and host C++20 requirement.
The CUDA standard and runtime settings above apply to your executable.

By default, ``dev`` is a global alias for ``ns::dev``. If your application
already uses that name, define ``NS_DISABLE_DEV_ALIAS`` before including
any Nucleus header and use qualified names such as ``ns::dev::Span<int>``.
You can disable the alias for just your application target.

.. code-block:: cmake

	target_compile_definitions(my_app PRIVATE NS_DISABLE_DEV_ALIAS)

During the 0.x series, specify a minor version to stay on a compatible
release line. For example, ``find_package(Nucleus 0.1.0 CONFIG REQUIRED)``
accepts 0.1.0 and later 0.1.x patches, but rejects 0.2.0. Add ``EXACT``
after the version to require that specific release. Omitting the version
leaves package selection unrestricted by version.

.. code-block:: text

	cmake -S . -B build -DCMAKE_PREFIX_PATH=/absolute/path/to/install -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release
	cmake --build build --config Release

Keep code that defines a kernel or calls ``launch`` or ``fill`` in a ``.cu``
file and include ``<nucleus/launch_utils.cuh>`` there. A host-only translation
unit can include focused headers such as ``<nucleus/runtime.h>``.

.. _embed-nucleus:

Embed a source checkout
-----------------------

From the root of your application repository, add the source as a Git submodule.

.. code-block:: bash

	git submodule add https://github.com/WenchaoHuang/nucleus.git third_party/nucleus

Replace the ``find_package`` line in the application above with the following
line. The target name stays the same.

.. code-block:: cmake

	add_subdirectory(third_party/nucleus)

To use a custom C++ namespace, set ``NS_NAMESPACE`` on the library after
``add_subdirectory``. The library and its consumers must use the same namespace.
``PUBLIC`` propagates the definition through ``Nucleus::nucleus``, including
when the target is installed.

.. code-block:: cmake

	target_compile_definitions(nucleus PUBLIC NS_NAMESPACE=engine::gpu)

This places ``Device`` in ``engine::gpu`` and device types in
``engine::gpu::dev``. The bundled tests, examples and tutorials use the
default namespace ``ns``.

On another machine, initialize the submodule before configuring. When building
a shared library on Windows, keep the directory containing the built
``nucleus.dll`` on ``PATH``, or copy it beside the executable after linking.

.. code-block:: cmake

	if(WIN32 AND NUCLEUS_BUILD_SHARED_LIB)
		add_custom_command(TARGET my_app POST_BUILD
			COMMAND ${CMAKE_COMMAND} -E copy_if_different
				$<TARGET_FILE:Nucleus::nucleus> $<TARGET_FILE_DIR:my_app>)
	endif()

Choose build options
--------------------

Pass these switches when configuring **the library**. For an embedded build,
set them before ``add_subdirectory``. Start a new build directory when you
change the generator or CUDA toolset.

.. list-table::
	:header-rows: 1
	:widths: 46 14 40

	* - Option
	  - Default
	  - Effect
	* - ``NUCLEUS_BUILD_SHARED_LIB``
	  - ON
	  - Build a DLL or shared object. A static copy in each of several plugins can give each plugin separate singleton state.
	* - ``NUCLEUS_CUDA_RUNTIME_STATIC``
	  - OFF
	  - Link the CUDA runtime statically. This setting is independent of how the Nucleus library is built.
	* - ``NUCLEUS_BUILD_TESTS``
	  - OFF
	  - Build the ``nucleus-tests`` CTest target.
	* - ``NUCLEUS_BUILD_EXAMPLES``
	  - OFF
	  - Build the programs listed in :doc:`examples`.

Verify the library
------------------

Reconfigure the same build to add the project test suite. This tests Nucleus
itself. The tutorial project has its own tests under ``build/tutorials``.

.. code-block:: text

	cmake -S . -B build/library -DNUCLEUS_BUILD_TESTS=ON
	cmake --build build/library --config Release --parallel
	ctest --test-dir build/library -C Release --output-on-failure

See :doc:`debugging` for package lookup, runtime loading and launch errors.
