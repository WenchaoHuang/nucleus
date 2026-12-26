# Copyright (c) 2025 Wenchao Huang <physhuangwenchao@gmail.com>
# 
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
# 
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
# 
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

# CMake 3.25.2 added support for CUDA_STANDARD 20 with NVCC 12.0 and newer.
cmake_minimum_required(VERSION 3.25.2)

# Target name
set(TARGET_NAME nucleus-tests)

# Source files
file(GLOB TEST_CPP_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")
file(GLOB TEST_CUDA_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*.cu")

# Create the executable target
add_executable(${TARGET_NAME} ${TEST_CPP_SOURCES} ${TEST_CUDA_SOURCES})

# Keep the runtime checks in optimized test builds.
foreach(config RELEASE RELWITHDEBINFO MINSIZEREL)
	foreach(lang CXX CUDA)
		string(REGEX REPLACE "(^| )[/-]DNDEBUG( |$)" " " CMAKE_${lang}_FLAGS_${config} "${CMAKE_${lang}_FLAGS_${config}}")
	endforeach()
endforeach()

# Link directories
target_link_libraries(${TARGET_NAME} PRIVATE Nucleus::nucleus)

# Link CUDA runtime library
if(NUCLEUS_CUDA_RUNTIME_STATIC)
	target_link_libraries(${TARGET_NAME} PRIVATE CUDA::cudart_static)
else()
	target_link_libraries(${TARGET_NAME} PRIVATE CUDA::cudart)
endif()

# MSVC settings
if(MSVC)
	target_compile_options(${TARGET_NAME} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/MP /W3 /WX /utf-8>)

	# CUDA 12.0 MSBuild tasks can race on the shared compiler PDB even with /FS.
	if(CMAKE_GENERATOR MATCHES "Visual Studio" AND CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 12.1)
		set_property(TARGET ${TARGET_NAME} PROPERTY VS_GLOBAL_BuildInParallel false)
	endif()
endif()

# NVCC flags
target_compile_options(${TARGET_NAME} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)

# Add test
add_test(NAME ${TARGET_NAME} COMMAND ${TARGET_NAME})
if(WIN32 AND NOT NUCLEUS_CUDA_RUNTIME_STATIC)
	set_tests_properties(${TARGET_NAME} PROPERTIES ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${CUDAToolkit_BIN_DIR}")
endif()

# CMake properties
set_target_properties(${TARGET_NAME} PROPERTIES
	CUDA_RESOLVE_DEVICE_SYMBOLS ON
	CUDA_SEPARABLE_COMPILATION ON
	FOLDER "Tests"
)
