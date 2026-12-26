# CMake 3.25.2 added support for CUDA_STANDARD 20 with NVCC 12.0 and newer.
cmake_minimum_required(VERSION 3.25.2)
project(NucleusTutorials LANGUAGES CXX CUDA)

if(NOT TARGET Nucleus::nucleus)
	find_package(Nucleus CONFIG REQUIRED)
endif()

set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
get_target_property(CMAKE_CUDA_RUNTIME_LIBRARY Nucleus::nucleus CUDA_RUNTIME_LIBRARY)

enable_testing()
foreach(lesson first_kernel copies strides events scratch graph images julia)
	add_executable(${lesson} ${lesson}.cu)
	target_link_libraries(${lesson} PRIVATE Nucleus::nucleus)
	add_test(NAME ${lesson} COMMAND ${lesson})
endforeach()
