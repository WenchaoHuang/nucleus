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

#include <nucleus/array.h>
#include <nucleus/stream.h>
#include <nucleus/device.h>
#include <nucleus/runtime.h>
#include <nucleus/texture.h>
#include <nucleus/surface.h>
#include <nucleus/image_1d.h>
#include <nucleus/image_2d.h>
#include <nucleus/image_3d.h>
#include <nucleus/image_cube.h>
#include <nucleus/launch_utils.cuh>
#include <stdexcept>

/*********************************************************************************
*******************************    test_texture    *******************************
*********************************************************************************/

__global__ void test_device_texture(dev::Tex1D<int> tex0, dev::Tex1DLod<int> tex1, dev::Tex1DLayered<int> tex2, dev::Tex1DLayeredLod<int> tex3,
									dev::Tex2D<float> tex4, dev::Tex2DLod<int> tex5, dev::Tex2DLayered<int> tex6, dev::Tex2DLayeredLod<int> tex7,
									dev::Tex3D<int> tex8, dev::Tex3DLod<int> tex9,
									dev::TexCube<int> tex10, dev::TexCubeLod<int> tex11, dev::TexCubeLayered<int> tex12, dev::TexCubeLayeredLod<int> tex13)
{
	//	1D
	tex0.empty();
	tex0.fetch(0.5f);
	tex0.handle();

	tex1.empty();
	tex1.fetch(0.5f, 0);
	tex1.grad(0.0f, 1.0f, 2.0f);
	tex1.handle();

	tex2.empty();
	tex2.fetch(0.5f, 0);
	tex2.handle();
	
	tex3.empty();
	tex3.fetch(0.5f, 0, 0.5f);
	tex3.grad(0.0f, 1, 1.0f, 2.0f);
	tex3.handle();

	//	2D
	tex4.empty();
	tex4.fetch(0.5f, 0.5f);
	tex4.handle();

	tex5.empty();
	tex5.fetch(0.5f, 0.2f, 0);
	tex5.grad(0.0f, 1.0f, { 2.0f, 1.0f }, { 1.0f, 2.0f });
	tex5.handle();

	tex6.empty();
	tex6.fetch(0.5f, 0.0f, 0);
	tex6.handle();

	tex7.empty();
	tex7.fetch(0.5f, 1.0f, 0, 0.5f);
	tex7.grad(0.0f, 2.0f, 1, { 1.0f, 1.0f }, { 2.0f, 2.0f });
	tex7.handle();

	//	3D
	tex8.empty();
	tex8.fetch(0.5f, 0.5f, 2.0f);
	tex8.handle();

	tex9.empty();
	tex9.fetch(0.5f, 0.2f, 1.0f, 0);
	tex9.grad(0.0f, 1.0f, 2.0f, { 2.0f, 1.0f, 2.0f, 2.0f }, { 1.0f, 2.0f, 2.0f, 3.0f });
	tex9.handle();

	//	Cube
	tex10.empty();
	tex10.fetch(0.5f, 0.2f, 0.3f);
	tex10.handle();

	tex11.empty();
	tex11.fetch(0.5f, 0.6f, 0.8f, 0);
	tex11.grad(0.0f, 1.0f, 2.0f, { 2.0f, 1.0f, 2.0f, 2.0f }, { 1.0f, 2.0f, 2.0f, 3.0f });
	tex11.handle();

	tex12.empty();
	tex12.fetch(0.5f, 2.0f, 3.0f, 0);
	tex12.handle();

	tex13.empty();
	tex13.fetch(0.5f, 0.3f, 0.1f, 0, 0.5f);
	tex13.grad(0.5f, 0.3f, 0.1f, 1, { 2.0f, 1.0f, 2.0f, 2.0f }, { 1.0f, 2.0f, 2.0f, 3.0f });
	tex13.handle();
}


__global__ void read_moved_image(ns::dev::Tex2D<float> texture, ns::dev::Surf2D<const float> surface, float * values)
{
	values[0] = texture.fetch(0.5f, 0.5f);
	values[1] = surface.read(1, 1);
}


void test_texture()
{
	auto device = ns::Runtime::device(0);
	auto allocator = device->default_allocator();
	auto & stream = device->default_stream();

	ns::Image2D<float> image(allocator, 3, 3);
	const float pixels[] = { 0, 1, 2, 3, 4, 5, 6, 7, 8 };
	stream.memcpy_2d(image.data(), pixels, 3 * sizeof(float), 3, 3);

	ns::Texture2D<float> source_texture(image);
	ns::Surface2D<float> source_surface(image);
	const auto texture = std::move(source_texture);
	const auto surface = std::move(source_surface);
	image = {};

	ns::Array<float> values(allocator, 2);
	stream.launch(read_moved_image, 1, 1)(texture.accessor(), surface.accessor(), values.data());

	float result[2];
	stream.memcpy(result, values.data(), 2).sync();
	if (result[0] != pixels[4] || result[1] != pixels[4])
		throw std::runtime_error("Texture and surface did not retain the shared image");

	//	1D
	ns::Texture1D<int> texture0(ns::Image1D<int>(allocator, 10));
	assert(texture0.image());
	
	ns::Texture1DLod<int> texture1(ns::Image1DLod<int>(allocator, 10, 2));
	assert(texture1.image());

	ns::Texture1DLayered<int> texture2(ns::Image1DLayered<int>(allocator, 10, 2));
	assert(texture2.image());

	ns::Texture1DLayeredLod<int> texture3(ns::Image1DLayeredLod<int>(allocator, 10, 2, 2));
	assert(texture3.image());

	//	2D
	ns::Texture2D<float> texture4(ns::Image2D<char>(allocator, 10, 10));
	assert(texture4.image());
	const auto handle = texture4.accessor().handle();
	ns::Texture2D<float> temp(std::move(texture4));
	if (!texture4.empty() || texture4.image() || temp.accessor().handle() != handle)
		throw std::runtime_error("Invalid texture move construction");
	texture4 = ns::Texture2D<float>(ns::Image2D<float>(allocator, 2, 2));
	texture4 = std::move(temp);
	if (!temp.empty() || texture4.accessor().handle() != handle || texture4.image().height() != 10)
		throw std::runtime_error("Invalid texture move assignment");

	ns::Texture2DLod<int> texture5(ns::Image2DLod<int>(allocator, 10, 10, 2));
	assert(texture5.image());

	ns::Texture2DLayered<int> texture6(ns::Image2DLayered<int>(allocator, 10, 10, 2));
	assert(texture6.image());

	ns::Texture2DLayeredLod<int> texture7(ns::Image2DLayeredLod<int>(allocator, 10, 10, 2, 2));
	assert(texture7.image());

	//	3D
	ns::Texture3D<int> texture8(ns::Image3D<int>(allocator, 10, 10, 10));
	assert(texture8.image());

	ns::Texture3DLod<int> texture9(ns::Image3DLod<int>(allocator, 10, 10, 10, 2));
	assert(texture9.image());

	//	Cube
	ns::TextureCube<int> texture10(ns::ImageCube<int>(allocator, 10));
	assert(texture10.image());

	ns::TextureCubeLod<int> texture11(ns::ImageCubeLod<int>(allocator, 10, 2));
	assert(texture11.image());

	ns::TextureCubeLayered<int> texture12(ns::ImageCubeLayered<int>(allocator, 10, 2));
	assert(texture12.image());

	ns::TextureCubeLayeredLod<int> texture13(ns::ImageCubeLayeredLod<int>(allocator, 10, 2, 2));
	assert(texture13.image());

	// Read mode: normalized float
	ns::Texture2D<float> texture14(ns::Image2D<char>(allocator, 10, 10));
	assert(texture14.image());

	stream.launch(test_device_texture, 1, 1)(texture0, texture1, texture2, texture3,
											 texture4, texture5, texture6, texture7,
											 texture8.accessor(), texture9.accessor(),
											 texture10, texture11, texture12, texture13);
	stream.sync();
}
