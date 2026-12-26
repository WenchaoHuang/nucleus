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

# Keep the library, install tree and standalone consumer separate for each linkage.
get_filename_component(source_dir "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)

if(NUCLEUS_BUILD_SHARED_LIB)
	set(build_dir "${CMAKE_CURRENT_BINARY_DIR}/build/shared")
else()
	set(build_dir "${CMAKE_CURRENT_BINARY_DIR}/build/static")
endif()

function(run_cmake)
	execute_process(COMMAND "${CMAKE_COMMAND}" ${ARGV}
		COMMAND_ECHO STDOUT
		COMMAND_ERROR_IS_FATAL ANY
	)
endfunction()

run_cmake(-S "${source_dir}" -B "${build_dir}/library"
	-DNUCLEUS_BUILD_SHARED_LIB=${NUCLEUS_BUILD_SHARED_LIB}
	-DCMAKE_BUILD_TYPE=Release
	-DNUCLEUS_BUILD_EXAMPLES=ON
	-DNUCLEUS_BUILD_TESTS=ON
)
run_cmake(--build "${build_dir}/library" --config Release --parallel)
run_cmake(--install "${build_dir}/library" --config Release --prefix "${build_dir}/install")
run_cmake(-S "${source_dir}/docs/tutorials/code" -B "${build_dir}/tutorials"
	"-DCMAKE_PREFIX_PATH=${build_dir}/install"
	-DCMAKE_BUILD_TYPE=Release
)
run_cmake(--build "${build_dir}/tutorials" --config Release --parallel)
