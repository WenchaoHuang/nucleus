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

# Add samples
add_subdirectory(graph)
add_subdirectory(silicon)
add_subdirectory(scratch_arena)
add_subdirectory(random_access)
add_subdirectory(pinned_memory)
add_subdirectory(default_allocator)
add_subdirectory(customized_allocator)
add_subdirectory(customized_pixel_type)

if(MSVC)
	add_subdirectory(julia_set)
	add_subdirectory(multi_gpu)
	add_subdirectory(dynamic_texture)
endif()
