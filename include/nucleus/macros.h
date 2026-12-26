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
#pragma once

#include <cstdio>
#include <assert.h>
#include "nucleus_export.h"
#include "nucleus_version.h"

/*********************************************************************************
***********************************    MSVC    ***********************************
*********************************************************************************/

#ifdef _MSC_VER
	#pragma warning(disable: 4201)		// Nonstandard extension used: nameless struct/union.

	#ifdef __INTELLISENSE__
		#undef __CUDACC__				// Work around Intellidiot parsing errors.
	#endif
#endif

/*********************************************************************************
****************************    Compiling Numbers     ****************************
*********************************************************************************/

#define NS_MIN(a, b)				(((a) < (b)) ? (a) : (b))
#define NS_MAX(a, b)				(((a) > (b)) ? (a) : (b))

/*********************************************************************************
***************************    CUDA Compatibilities    ***************************
*********************************************************************************/

#if defined(__CUDACC__)
	#define	NS_INLINE						__inline__
	#define NS_ALIGN(n)						__align__(n)
	#define NS_FORCE_INLINE					__forceinline__
	#define	NS_CUDA_CALLABLE				__host__ __device__
	#define	NS_CUDA_CALLABLE_INLINE			__host__ __device__ __inline__
#else
	#define	NS_INLINE						inline
	#define NS_ALIGN(n)						alignas(n)
	#define	NS_CUDA_CALLABLE
	#define	NS_CUDA_CALLABLE_INLINE			inline

	#if defined(_MSC_VER)
		#define NS_FORCE_INLINE				__forceinline
	#else
		#define NS_FORCE_INLINE				__attribute__((always_inline)) inline
	#endif

	#ifndef __device__
		#define __device__
	#endif
#endif

#if defined(__CUDA_ARCH__)
	#define	NS_ASSERT(expression)
#else
	#define	NS_ASSERT(expression)			assert(expression)
#endif

/*********************************************************************************
**********************************    Utils    ***********************************
*********************************************************************************/

#define NS_NODISCARD						[[nodiscard]]

#if defined(_MSC_VER)
	#define NS_NOVTABLE						__declspec(novtable)
#else
	#define NS_NOVTABLE
#endif

// NVCC recognizes the standard attribute while MSVC requires its vendor spelling.
#if defined(_MSC_VER) && defined(__CUDACC__)
	#define NS_NO_UNIQUE_ADDRESS			[[msvc::no_unique_address]] [[no_unique_address]]
#elif defined(_MSC_VER)
	#define NS_NO_UNIQUE_ADDRESS			[[msvc::no_unique_address]]
#else
	#define NS_NO_UNIQUE_ADDRESS			[[no_unique_address]]
#endif

#if defined(DEBUG) || defined(_DEBUG)
	#define NS_DEBUG
#endif

/*********************************************************************************
*******************************    Noncopyable    ********************************
*********************************************************************************/

#define NS_NONCOPYABLE(ClassName)												\
																				\
	ClassName(const ClassName&) = delete;										\
																				\
	ClassName & operator=(const ClassName&) = delete;							\

/*********************************************************************************
*************************    Nonrebindable Handle Ref    *************************
*********************************************************************************/

#define NS_NONREBINDABLE_HANDLE_REF(ClassName)									\
																				\
	ClassName & operator=(const ClassName&) = delete;							\
																				\
	ClassName(std::nullptr_t) = delete;											\
																				\
	ClassName(int) = delete;													\

/*********************************************************************************
********************************    Namespace    *********************************
*********************************************************************************/

#ifndef NS_NAMESPACE
	#define NS_NAMESPACE				ns
#endif

#define NS_USING_NAMESPACE				using namespace ::NS_NAMESPACE;

namespace NS_NAMESPACE { namespace dev {} }

#ifndef NS_DISABLE_DEV_ALIAS
	namespace dev = ::NS_NAMESPACE::dev;
#endif
