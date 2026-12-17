/**
 *	Copyright (c) 2026 Wenchao Huang <physhuangwenchao@gmail.com>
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

#include "scene.cuh"

#ifdef _WIN32
	#include <io.h>
	#include <chrono>
	#include <thread>
	#include <fcntl.h>
#endif

#include <nucleus/array.h>
#include <nucleus/device.h>
#include <nucleus/logger.h>
#include <nucleus/stream.h>
#include <nucleus/runtime.h>
#include <nucleus/surface.h>
#include <nucleus/texture.h>
#include <nucleus/image_2d.h>
#include <nucleus/array_2d.h>

#include <string_view>
#include <cstdlib>
#include <fstream>
#include <vector>
#include <cstdio>
#include <cmath>


int main(int argc, char ** argv)
{
	constexpr int duration = 12, fps = 30;
	const bool render = argc > 1 && std::string_view(argv[1]) == "--render";
	if (render)
	{
		// Reserve stdout for raw frames, even when the runtime prints device information.
		ns::Logger::instance()->register_callback([](const char *, int, const char *, ns::Logger::Level, const char * message)
		{
			std::fprintf(stderr, "%s\n", message);
		});
#ifdef _WIN32
		_setmode(_fileno(stdout), _O_BINARY);
#endif
	}

	auto device = ns::Runtime::device(0);
	auto allocator = device->default_allocator();
	auto & stream = device->default_stream();

	ns::Array2D<float4> scene(allocator, width, height);
	ns::Image2D<float4> glow(allocator, width / 4, height / 4);
	ns::Surface2D<float4> surface(glow);
	ns::Sampler sampler;
	sampler.s_rgb = false;
	sampler.address_mode[0] = sampler.address_mode[1] = ns::AddressMode::Clamp;
	ns::Texture2D<float4> texture(glow, sampler);
	ns::Array<ColorRGB> pixels(allocator, width * height);
	std::vector<ColorRGB> frame(pixels.size());

	const dim3 block(16, 16);
	const dim3 grid(ns::ceil_div(width, block.x), ns::ceil_div(height, block.y));
	const dim3 glow_grid(ns::ceil_div(glow.width(), block.x), ns::ceil_div(glow.height(), block.y));
	const auto track_blocks = ns::ceil_div(electron_count * samples_per_track, 256);

	auto draw = [&](double seconds)
	{
		const float phase = 1.0f + tau * float(std::fmod(seconds, duration) / duration);
		stream.launch(draw_nucleus, grid, block)(scene.span(), phase);
		stream.launch(draw_tracks, track_blocks, 256)(scene.span(), phase);
		stream.launch(draw_dust, ns::ceil_div(dust_count, 256), 256)(scene.span(), phase);
		stream.launch(downsample, glow_grid, block)(scene.cspan(), surface.accessor());
		stream.launch(develop, grid, block)(scene.cspan(), texture.accessor(), pixels.span());
		stream.memcpy(frame, pixels.cspan()).sync();
	};

	if (render)
	{
		for (int i = 0; i < duration * fps; ++i)
		{
			draw(double(i) / fps);
			if (std::fwrite(frame.data(), sizeof(ColorRGB), frame.size(), stdout) != frame.size())
				return 1;
		}
		return std::fflush(stdout) == 0 ? 0 : 1;
	}

#ifdef _WIN32
	if (argc == 1)
	{
		ExampleWindow window("Nucleus  |  Silicon-28", width, height);
		window.show();

		using Clock = std::chrono::steady_clock;
		const auto start = Clock::now();
		while (!window.closed())
		{
			window.processEvents();
			if (window.closed())
				break;
			const auto now = Clock::now();
			const double seconds = std::chrono::duration<double>(now - start).count();
			draw(seconds);
			window.updateImage(frame);
			std::this_thread::sleep_until(now + std::chrono::microseconds(16667));
		}
		return 0;
	}
#endif

	const int index = argc > 1 ? std::atoi(argv[1]) : 0;
	draw(double(index) / fps);
	std::ofstream file("silicon.ppm", std::ios::binary);
	file << "P6\n" << width << ' ' << height << "\n255\n";
	for (const auto & pixel : frame)
	{
		const auto * bgra = reinterpret_cast<const char *>(&pixel);
		file.put(bgra[2]).put(bgra[1]).put(bgra[0]);
	}
	file.close();
	return file ? 0 : 1;
}
