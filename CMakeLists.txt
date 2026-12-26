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

# Project name: Nucleus
project(Nucleus VERSION 0.1.0 LANGUAGES CXX CUDA)

# Find CUDA Toolkit 12.0 or newer (required for C++20 support)
find_package(CUDAToolkit 12.0 REQUIRED)

# Organize targets into folders
set_property(GLOBAL PROPERTY USE_FOLDERS ON)

# Library options
option(NUCLEUS_BUILD_TESTS "Build tests for Nucleus library" OFF)
option(NUCLEUS_BUILD_EXAMPLES "Build examples for Nucleus library" OFF)
option(NUCLEUS_BUILD_SHARED_LIB "Build Nucleus as shared library" ON)
option(NUCLEUS_CUDA_RUNTIME_STATIC "Use static CUDA runtime" OFF)

# Set CUDA runtime library type based on the option
if(NUCLEUS_CUDA_RUNTIME_STATIC)
	set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
else()
	set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
endif()

# Target name
set(TARGET_NAME nucleus)

# Set C++ standard
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Source files
file(GLOB NUCLEUS_SOURCES CONFIGURE_DEPENDS
	"${PROJECT_SOURCE_DIR}/include/nucleus/*.h"
	"${PROJECT_SOURCE_DIR}/include/nucleus/*.cuh"
	"${PROJECT_SOURCE_DIR}/src/*.cpp"
	"${PROJECT_SOURCE_DIR}/src/*.cu"
)

# Generate public compile-time version definitions.
configure_file(
	${CMAKE_CURRENT_SOURCE_DIR}/cmake/nucleus_version.h.in
	${CMAKE_CURRENT_BINARY_DIR}/nucleus_version.h
	@ONLY
)

# Build library
if(NUCLEUS_BUILD_SHARED_LIB)
	# Create the shared library
	add_library(${TARGET_NAME} SHARED ${NUCLEUS_SOURCES})

	# Export macro
	target_compile_definitions(${TARGET_NAME} PRIVATE NS_API_BUILD)

	# Export header
	configure_file(
		${CMAKE_CURRENT_SOURCE_DIR}/cmake/${TARGET_NAME}_export_shared.h
		${CMAKE_CURRENT_BINARY_DIR}/${TARGET_NAME}_export.h
		COPYONLY
	)
else()
	# Create the static library
	add_library(${TARGET_NAME} STATIC ${NUCLEUS_SOURCES})

	# Export header
	configure_file(
		${CMAKE_CURRENT_SOURCE_DIR}/cmake/${TARGET_NAME}_export_static.h
		${CMAKE_CURRENT_BINARY_DIR}/${TARGET_NAME}_export.h
		COPYONLY
	)

	# Warn about potential issues with static library linking
	 message(WARNING
		"NUCLEUS_BUILD_SHARED_LIB is OFF. When the static Nucleus library is linked "
		"into multiple shared libraries or modules, each may have its own singleton "
		"instances. Ensure singleton state remains consistent across module boundaries."
	 )
endif()

# Public namespaced alias
add_library(Nucleus::nucleus ALIAS ${TARGET_NAME})

# Set target properties
target_compile_features(${TARGET_NAME} PUBLIC cxx_std_20)

# Link directories
if(NUCLEUS_CUDA_RUNTIME_STATIC)
	target_link_libraries(${TARGET_NAME} PRIVATE CUDA::cudart_static)
else()
	target_link_libraries(${TARGET_NAME} PRIVATE CUDA::cudart)
endif()

# Set CUDA runtime library property for consumers
set_property(TARGET ${TARGET_NAME} APPEND PROPERTY EXPORT_PROPERTIES CUDA_RUNTIME_LIBRARY)

# Include directories
target_include_directories(${TARGET_NAME} PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}>)
target_include_directories(${TARGET_NAME} PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_include_directories(${TARGET_NAME} PUBLIC $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_include_directories(${TARGET_NAME} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include/nucleus)

# MSVC settings
if(MSVC)
	target_compile_options(${TARGET_NAME} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/MP /W4 /WX /utf-8>)

	# CUDA 13.2+ (CCCL) requires the conforming preprocessor; propagate to all consumers via PUBLIC
	target_compile_options(${TARGET_NAME} PUBLIC $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>)

	# Ensure UTF-8 encoding for CUDA compilation as well; propagate to all consumers via PUBLIC
	target_compile_options(${TARGET_NAME} PUBLIC $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>)
endif()

if(MSVC)
	# Place example and test executables beside the Nucleus library.
	if(NUCLEUS_BUILD_SHARED_LIB)
		set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "$<TARGET_FILE_DIR:${TARGET_NAME}>")
	endif()

	# Load the custom helper that adds a dummy.cpp source file
	include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/add_dummy_cpp.cmake)
endif()

# Install the library and its public headers.
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/install_target.cmake)
install_target(${TARGET_NAME})

# Optional: Add examples if enabled
if(NUCLEUS_BUILD_EXAMPLES)
	add_subdirectory(examples)
endif()

# Optional: Add tests if enabled
if(NUCLEUS_BUILD_TESTS)
	enable_testing()
	add_subdirectory(tests)
endif()
