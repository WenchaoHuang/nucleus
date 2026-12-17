# Nucleus


[![License](https://img.shields.io/github/license/WenchaoHuang/Nucleus)](LICENSE)
[![Build (Linux)](https://github.com/WenchaoHuang/Nucleus/actions/workflows/build-linux.yml/badge.svg)](https://github.com/WenchaoHuang/Nucleus/actions/workflows/build-linux.yml)
[![Build (Windows)](https://github.com/WenchaoHuang/Nucleus/actions/workflows/build-windows.yml/badge.svg)](https://github.com/WenchaoHuang/Nucleus/actions/workflows/build-windows.yml)
[![GitHub Pages](https://img.shields.io/badge/docs-GitHub%20Pages-8cff56?logo=github)](https://wenchaohuang.github.io/nucleus/)
[![GitHub commit activity](https://img.shields.io/github/commit-activity/y/WenchaoHuang/Nucleus/main)](https://github.com/WenchaoHuang/Nucleus/commits/main)

**Write CUDA in modern C++.** Nucleus is a C++20 interface to the CUDA Runtime. Manage GPU memory, sample images, and launch kernels with types the compiler can check.

*Nucleus is under active development. The API is unstable, and production use is not yet recommended.*
[Quick start](#quick-start) · [Why Nucleus?](#why-nucleus) · [Nucleus and CCCL](#how-does-nucleus-relate-to-cccl) · [Installation](https://wenchaohuang.github.io/nucleus/guide/installation.html) · [Tutorials](https://wenchaohuang.github.io/nucleus/tutorials/index.html) · [Examples](https://wenchaohuang.github.io/nucleus/guide/examples.html) · [API reference](https://wenchaohuang.github.io/nucleus/api/index.html)

[![Silicon-28 with fourteen luminous electron trails around its nucleus](docs/_static/silicon.webp)](https://wenchaohuang.github.io/nucleus/)

**Silicon-28** · [Watch in the browser](https://wenchaohuang.github.io/nucleus/) · [Build the renderer](https://wenchaohuang.github.io/nucleus/guide/examples.html#silicon-28) · [CUDA source](examples/silicon/main.cu)

**One image, two views.** Silicon-28 writes the glow through a surface and samples it through a texture in the next pass. [Dynamic Texture](examples/dynamic_texture/main.cu) uses the same pattern to write 8-bit pixels and sample filtered floats from one CUDA array.

```cpp
ns::Image2D<unsigned char> image(allocator, width, height);
ns::Surface2D<unsigned char> surface(image);
ns::Texture2D<float> texture(image);
```

Host-only `.cpp` files need **no CUDA headers**. Compile your `.cu` files with **CUDA Toolkit 12.0+**.

## Quick start

**Remap an image in one kernel.** A UV map tells each output pixel where to sample the input. This map rotates a 4 × 4 image 90° clockwise and shrinks it to 2 × 2. Save as `main.cu` and [link with Nucleus](https://wenchaohuang.github.io/nucleus/guide/installation.html#link-your-own-program).

```cpp
#include <nucleus/array.h>
#include <nucleus/device.h>
#include <nucleus/image_2d.h>
#include <nucleus/launch_utils.cuh>
#include <nucleus/runtime.h>
#include <nucleus/stream.h>
#include <nucleus/surface.h>
#include <nucleus/texture.h>
#include <iostream>

__global__ void remap(dev::Tex2D<float> src,
	dev::Span<const float2> uv, dev::Surf2D<float> dst)
{
	CUDA_for(i, uv.size());
	const auto [u, v] = uv[i];
	dst.write(src.fetch(u, v), i % dst.width(), i / dst.width());
}

int main()
{
	auto device = ns::Runtime::device(0);
	auto allocator = device->default_allocator();
	ns::Stream & stream = device->default_stream();

	ns::Image2D<float> src(allocator, 4, 4), dst(allocator, 2, 2);
	ns::Texture2D<float> texture(src, { .s_rgb = false });
	ns::Surface2D<float> surface(dst);
	ns::Array<float2> uv(allocator, 4);

	const float input[]{
		 0,  1,  2,  3,
		 4,  5,  6,  7,
		 8,  9, 10, 11,
		12, 13, 14, 15
	};
	const float2 clockwise[]{
		{ 0.25f, 0.75f }, { 0.25f, 0.25f },
		{ 0.75f, 0.75f }, { 0.75f, 0.25f }
	};
	float output[4];

	stream.memcpy_2d(src.data(), input, 4 * sizeof(float), 4, 4)
		.memcpy(uv.span(), clockwise)
		.launch(remap, 1, 32)(texture, uv, surface)
		.memcpy_2d(output, 2 * sizeof(float), dst.cdata(), 2, 2)
		.sync();

	for (float pixel : output)
		std::cout << pixel << ' ';
	std::cout << std::endl;  // 10.5 2.5 12.5 4.5
}
```

The first coordinate, `(0.25, 0.75)`, samples the lower-left quadrant. Hardware bilinear filtering averages **8, 9, 12, and 13** to give **10.5**. Change the coordinate map to crop, flip, or warp the image with the same kernel.

## Why Nucleus?

**The kernel signature describes the data.** Pass host objects directly to `stream.launch`. The compiler checks each conversion, so swapping `texture` and `surface` is a compile-time error.

| Host object | Kernel parameter | Access |
| --- | --- | --- |
| `ns::Texture2D<float>` | `dev::Tex2D<float>` | Sample at normalized coordinates |
| `ns::Array<float2>` | `dev::Span<const float2>` | Read one UV pair per output pixel |
| `ns::Surface2D<float>` | `dev::Surf2D<float>` | Write at integer pixel coordinates |

**Surface coordinates are in pixels.** For a `float4` image, the [surface wrapper](include/nucleus/device_surface.h) computes the byte offset from the pixel type.

```cpp
surf2Dwrite(value, handle, x * sizeof(float4), y);  // CUDA
surface.write(value, x, y);                         // Nucleus
```

**Ownership stays on the host.** `Array` and `Image2D` manage allocations with RAII. Kernels receive lightweight views. Keep the owners and bindings alive until `sync()` returns. Use [subspans](https://wenchaohuang.github.io/nucleus/tutorials/copies.html) for slices, [`MDSpan`](https://wenchaohuang.github.io/nucleus/tutorials/strides.html) for strided data, or [`ImagePtr`](https://wenchaohuang.github.io/nucleus/tutorials/images.html) for a rectangular transfer.

**Execution order is explicit.** A stream runs copies and kernels in order. Use an [event](https://wenchaohuang.github.io/nucleus/tutorials/events.html) to make a second stream wait for a result, or record dependencies in a [CUDA graph](https://wenchaohuang.github.io/nucleus/tutorials/graph.html) for repeated work.

You can record the last two [Silicon-28 kernels](examples/silicon/scene.cuh) once and replay them for each frame. The dependency `{ ready }` makes `develop` wait for `downsample` to finish writing the glow.

```cpp
ns::Graph graph;
graph.restart();
auto ready = graph.launch(downsample, glow_grid, block)(scene, surface);
graph.launch(develop, { ready }, grid, block)(scene, texture, pixels);

// Submit the recorded passes each time a new scene is ready.
graph.execute(&stream);
```

### How does Nucleus relate to CCCL?

> Nucleus complements NVIDIA's CUDA Core Compute Libraries (CCCL).
>
> While CCCL provides general-purpose CUDA C++ facilities, parallel algorithms, and computational primitives, Nucleus focuses on a cohesive interface for GPU resources, typed images, memory management, and kernel execution.
>
> Nucleus exposes native CUDA handles and device pointers, allowing integration with existing CUDA libraries such as CUB and Thrust.

This [CUB](https://github.com/NVIDIA/cccl) reduction uses device pointers from Nucleus arrays and runs on the same CUDA stream.

```cpp
auto status = cub::DeviceReduce::Sum(scratch.data(), bytes,
	values.data(), total.data(), count, stream.handle());
```

## Build and explore

- [Install Nucleus](https://wenchaohuang.github.io/nucleus/guide/installation.html) on Linux or Windows with CMake 3.18+ and link to `Nucleus::nucleus`.
- [Run your first kernel](https://wenchaohuang.github.io/nucleus/tutorials/first-kernel.html), [reuse scratch memory](https://wenchaohuang.github.io/nucleus/tutorials/scratch.html), or [download all eight tutorials](https://wenchaohuang.github.io/nucleus/nucleus-tutorials.zip).
- [Gluon](https://github.com/WenchaoHuang/Gluon) uses Nucleus arrays, images, and streams for ray tracing with NVIDIA OptiX.


## License

Nucleus is distributed under the terms of the [MIT License](LICENSE).

