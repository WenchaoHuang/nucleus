/**
 *	Copyright (c) 2025 Wenchao Huang <physhuangwenchao@gmail.com>
 *
 *	Permission is hereby granted, free of charge, to any person obtaining a copy
 *	of this software and associated documentation files (the "Software"), to deal
 *	in the Software without restriction, including without limitation the rights
 *	to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 *	copies of the Software, and to permit persons to whom the Software is
 *	furnished to do so, subject to the following conditions:
 *
 *	The above copyright notice and this permission notice shall be included in all
 *	copies or substantial portions of the Software.
 *
 *	THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 *	IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 *	FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 *	AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 *	LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 *	OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 *	SOFTWARE.
 */

#include <cuda_runtime.h>
#include <nucleus/format.h>
#include <nucleus/vector_types.h>
#include <type_traits>

/*********************************************************************************
****************************    vector_types_test    *****************************
*********************************************************************************/

template<typename Type> concept has_texel_type = requires { typename ns::detail::cuda_texel_type_t<Type>; };

static_assert(has_texel_type<ns::float4>);
static_assert(!has_texel_type<ns::float3>);
static_assert(ns::format_of_v<ns::float4> == ns::Format::Float4);
static_assert(ns::format_info<ns::Format::Float4>::component_count == 4);
static_assert(std::is_same_v<ns::detail::cuda_builtin_type_t<ns::float4>, ::float4>);
static_assert(std::is_same_v<ns::detail::cuda_texel_type_t<ns::float4>, ::float4>);

static_assert(!ns::is_binary_compatible_v<ns::int2, ::int4>);
static_assert(ns::is_binary_compatible_v<ns::int2, ::int2>);
static_assert(ns::is_binary_compatible_v<ns::int3, ::int3>);
static_assert(ns::is_binary_compatible_v<ns::int4, ::int4>);

static_assert(ns::is_binary_compatible_v<ns::uint2, ::uint2>);
static_assert(ns::is_binary_compatible_v<ns::uint3, ::uint3>);
static_assert(ns::is_binary_compatible_v<ns::uint4, ::uint4>);

static_assert(ns::is_binary_compatible_v<ns::char2, ::char2>);
static_assert(ns::is_binary_compatible_v<ns::char3, ::char3>);
static_assert(ns::is_binary_compatible_v<ns::char4, ::char4>);

static_assert(ns::is_binary_compatible_v<ns::uchar2, ::uchar2>);
static_assert(ns::is_binary_compatible_v<ns::uchar3, ::uchar3>);
static_assert(ns::is_binary_compatible_v<ns::uchar4, ::uchar4>);

static_assert(ns::is_binary_compatible_v<ns::short2, ::short2>);
static_assert(ns::is_binary_compatible_v<ns::short3, ::short3>);
static_assert(ns::is_binary_compatible_v<ns::short4, ::short4>);

static_assert(ns::is_binary_compatible_v<ns::float2, ::float2>);
static_assert(ns::is_binary_compatible_v<ns::float3, ::float3>);
static_assert(ns::is_binary_compatible_v<ns::float4, ::float4>);

static_assert(ns::is_binary_compatible_v<ns::double2, ::double2>);
static_assert(ns::is_binary_compatible_v<ns::double3, ::double3>);
#if __CUDACC_VER_MAJOR__ >= 13
static_assert(ns::is_binary_compatible_v<ns::double4, ::double4>);
static_assert(ns::is_binary_compatible_v<ns::double4_16a, ::double4_16a>);
static_assert(ns::is_binary_compatible_v<ns::double4_32a, ::double4_32a>);
#else
static_assert(ns::is_binary_compatible_v<ns::double4, ::double4>);
static_assert(ns::is_binary_compatible_v<ns::double4_16a, ::double4>);
#endif

static_assert(ns::is_binary_compatible_v<ns::ushort2, ::ushort2>);
static_assert(ns::is_binary_compatible_v<ns::ushort3, ::ushort3>);
static_assert(ns::is_binary_compatible_v<ns::ushort4, ::ushort4>);

static_assert(ns::is_binary_compatible_v<ns::longlong2, ::longlong2>);
static_assert(ns::is_binary_compatible_v<ns::longlong3, ::longlong3>);
#if __CUDACC_VER_MAJOR__ >= 13
static_assert(ns::is_binary_compatible_v<ns::longlong4, ::longlong4>);
static_assert(ns::is_binary_compatible_v<ns::longlong4_16a, ::longlong4_16a>);
static_assert(ns::is_binary_compatible_v<ns::longlong4_32a, ::longlong4_32a>);
#else
static_assert(ns::is_binary_compatible_v<ns::longlong4, ::longlong4>);
static_assert(ns::is_binary_compatible_v<ns::longlong4_16a, ::longlong4>);
#endif

static_assert(ns::is_binary_compatible_v<ns::ulonglong2, ::ulonglong2>);
static_assert(ns::is_binary_compatible_v<ns::ulonglong3, ::ulonglong3>);
#if __CUDACC_VER_MAJOR__ >= 13
static_assert(ns::is_binary_compatible_v<ns::ulonglong4, ::ulonglong4>);
static_assert(ns::is_binary_compatible_v<ns::ulonglong4_16a, ::ulonglong4>);
#else
static_assert(ns::is_binary_compatible_v<ns::ulonglong4, ::ulonglong4>);
static_assert(ns::is_binary_compatible_v<ns::ulonglong4_16a, ::ulonglong4>);
#endif
