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

#include "fwd.h"
#include "format.h"
#include "sampler.h"
#include "device_texture.h"
#include <utility>

namespace NS_NAMESPACE
{
	class ImageBase;

	/*****************************************************************************
	*****************************    TextureBase    ******************************
	*****************************************************************************/

	//!	@brief		Base class to manage CUDA texture resources.
	class TextureBase
	{
		NS_NONCOPYABLE(TextureBase)

	protected:

		/**
		 *	@brief		Binds a image memory as the texture resource.
		 *	@param[in]	image - Shared pointer to the image object.
		 *	@param[in]	sampler - Sampler for texture fetched.
		 *	@param[in]	view_format - View format of texture (internal use).
		 *	@throws		ErrorCode - In case of failure.
		 */
		NS_API explicit TextureBase(std::shared_ptr<ImageBase> image, Sampler sampler, Format view_format);

		//!	@brief		Move constructor. Transfers ownership from another texture.
		TextureBase(TextureBase && rhs) noexcept : image_(std::move(rhs.image_)), texture_(std::exchange(rhs.texture_, 0)), sampler_(rhs.sampler_) {}

		//!	@brief		Move assignment operator. Transfers ownership from another texture.
		TextureBase & operator=(TextureBase && rhs) noexcept
		{
			if (this != &rhs)
			{
				TextureBase previous(std::move(rhs));
				std::swap(sampler_, previous.sampler_);
				std::swap(texture_, previous.texture_);
				std::swap(image_, previous.image_);
			}
			return *this;
		}

		//!	@brief		Destructor
		NS_API ~TextureBase();

	public:

		//!	@brief		Returns sampler of the texture object.
		const Sampler & sampler() const { return sampler_; }

		//!	@brief		Checks if the surface is empty.
		bool empty() const { return texture_ == 0; }

	protected:

		std::shared_ptr<ImageBase>		image_;
		cudaTextureObject_t				texture_;
		Sampler							sampler_;
	};

	/*****************************************************************************
	******************************    Texture<T>    ******************************
	*****************************************************************************/

	//!	@brief		Internal texture template for textures with floating-type texel format.
	template<template<typename> class ImageTemplate, template<typename> class dev_tex_template, typename Type> class Texture : public TextureBase
	{

	public:

		/**
		 *	@brief		Binds a texture memory as the texture resource.
		 *	@param[in]	image - The image object.
		 *	@param[in]	sampler - Sampler for texture fetched.
		 *	@throws		ErrorCode - In case of failure.
		 */
		Texture(const ImageTemplate<Type> & image, Sampler sampler = Sampler()) : TextureBase(std::make_shared<ImageTemplate<Type>>(image), sampler, ns::FormatOf<Type>::value) {}


		/**
		 *	@brief		Binds a texture memory as the texture resource.
		 *	@param[in]	image - Shared pointer to the memory object.
		 *	@param[in]	sampler - Sampler for texture fetched.
		 *	@details	Force set ReadMode::eNormalizedFloat to 1.
		 *	@throws		ErrorCode - In case of failure.
		 */
		template<typename StorageType> Texture(const ImageTemplate<StorageType> & image, Sampler sampler = Sampler()) : TextureBase(std::make_shared<ImageTemplate<StorageType>>(image), sampler, ns::FormatOf<Type>::value)
		{
			//!	@brief		Validate that source and destination formats have the same number of components.
			static_assert(FormatInfo<ns::FormatOf<StorageType>::value>::component_count == FormatInfo<ns::FormatOf<Type>::value>::component_count,
						  "Source and destination formats must have the same component count.");

			//!	@brief		Prohibit unsigned integer source formats.
			static_assert(!std::is_same_v<typename FormatInfo<ns::FormatOf<StorageType>::value>::component_type, unsigned int>,
						  "Unsigned integer source formats are not supported.");

			//!	@brief		Prohibit signed integer source formats.
			static_assert(!std::is_same_v<typename FormatInfo<ns::FormatOf<StorageType>::value>::component_type, int>,
						  "Signed integer source formats are not supported.");

			//!	@brief		Enforce float destination format.
			static_assert(std::is_same_v<typename FormatInfo<ns::FormatOf<Type>::value>::component_type, float>,
						  "Destination format must use float components.");
		}

	public:

		//!	@brief		Returns shared pointer to the binded texture memory.
		ImageTemplate<void> image() const { return image_ ? *std::static_pointer_cast<ImageTemplate<void>>(image_) : ImageTemplate<void>(); }

		//!	@brief		Converts to a device texture object for kernal access.
		operator dev_tex_template<Type>() const { return dev_tex_template<Type>(texture_); }

		//!	@brief		Returns device accessor explicitly.
		dev_tex_template<Type> accessor() const { return dev_tex_template<Type>(texture_); }
	};
}
