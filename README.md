# Nucleus: Clear Resource and Execution Semantics for CUDA

[![License](https://img.shields.io/github/license/WenchaoHuang/Nucleus)](LICENSE)
[![Build (Linux)](https://github.com/WenchaoHuang/Nucleus/actions/workflows/build-linux.yml/badge.svg)](https://github.com/WenchaoHuang/Nucleus/actions/workflows/build-linux.yml)
[![Build (Windows)](https://github.com/WenchaoHuang/Nucleus/actions/workflows/build-windows.yml/badge.svg)](https://github.com/WenchaoHuang/Nucleus/actions/workflows/build-windows.yml)
[![GitHub Pages](https://img.shields.io/badge/docs-GitHub%20Pages-8cff56?logo=github)](https://wenchaohuang.github.io/nucleus/)
[![GitHub commit activity](https://img.shields.io/github/commit-activity/y/WenchaoHuang/Nucleus/main)](https://github.com/WenchaoHuang/Nucleus/commits/main)

> [!WARNING]
> **This project is under active development.** The API is unstable; features may be added or removed and breaking changes may occur without notice as the design is refined. It is currently not recommended for production use.

## Overview

Nucleus is an open-source C++20 library that gives CUDA programs clear resource and execution semantics, making GPU code easier to build, compose, and maintain.

[![A silicon nucleus surrounded by fourteen luminous trails](docs/_static/silicon.webp)](https://wenchaohuang.github.io/nucleus/)

[Watch Silicon-28](https://wenchaohuang.github.io/nucleus/) · [Build the animation](https://wenchaohuang.github.io/nucleus/guide/examples.html#silicon-28) · [CUDA source](examples/silicon)

It provides typed memory, RAII ownership, and explicit execution through streams, events, and graphs over the CUDA Runtime API. These building blocks help you connect kernels into applications while keeping resource lifetimes, data movement, and synchronization visible in the code.

The same ownership and execution contracts apply to CUDA code written by hand or with AI assistance. Nucleus makes those contracts easier to express and review; applications remain responsible for kernel correctness, execution dependencies, and performance validation.

Key design goals:

- **Typed Interfaces** — Arrays, device pointers, and spans carry element types and dimensions across API boundaries. Non-owning views make kernel inputs explicit.
- **Explicit Ownership** — RAII manages resource cleanup. Arrays own their allocations, views borrow storage, and images share their underlying CUDA allocation. Each resource type defines its ownership behavior.
- **Visible Execution** — Streams, events, and graphs express submission order, dependencies, and completion. Fluent stream operations keep related launches, copies, and synchronization together.
- **Reusable Building Blocks** — Allocators, scratch memory, and separate image storage and sampling objects support composition across workloads.
- **Focused Headers** — Include individual host-side headers without directly including CUDA headers. Headers that define device code, such as `launch_utils.cuh`, belong in `.cu` files compiled by `nvcc`.

See [Resource and Execution Contracts](#resource-and-execution-contracts) for the responsibilities that remain with the caller, and [Quick Start](#quick-start) for a complete allocation, launch, and readback example.

The [documentation](https://wenchaohuang.github.io/nucleus/) includes [installation instructions](https://wenchaohuang.github.io/nucleus/guide/installation.html), [eight hands-on CUDA tutorials](https://wenchaohuang.github.io/nucleus/tutorials/index.html) and an [API reference](https://wenchaohuang.github.io/nucleus/api/index.html). The [tutorial sources](docs/tutorials/code) and [local preview instructions](docs/README.md) are included in this checkout.

For OptiX ray tracing, see the companion [Gluon](https://github.com/WenchaoHuang/Gluon) library.

## Features

- Device enumeration and properties via `ns::Runtime` and `ns::Device`
- CUDA stream management with a fluent API (`stream.launch(…)(args…)`, `stream.memcpy(…)`, `stream.sync()`)
- Typed 1-D, 2-D, and 3-D device arrays (`ns::Array<T>`, `ns::Array2D<T>`, `ns::Array3D<T>`)
- Pluggable allocator interface (`ns::Allocator`, `ns::DeviceAllocator`, `ns::HostAllocator`)
- Reusable temporary memory backed by a cached buffer (`ns::ScratchArena`)
- CUDA events and timing (`ns::Event`, `ns::TimedEvent`, `ns::ScopedTimer`)
- CUDA graph support with automatic topology caching and parameter update (`ns::Graph`)
- Texture and surface objects with full dimensionality support (1-D/2-D/3-D, cubemap, layered, mipmapped)
- Kernel-launch helpers: `ns::ceil_div`, `ns::align_up`, `CUDA_for` / `NS_BOUNDS_CHECK` bounds-check macros
- `ns::Span<T>` — host-only compatibility patch that backports the C++26 `std::span` initializer-list behavior to C++20, including const views
- Multidimensional device views (`ns::dev::MDSpan`) with static or dynamic extents and configurable strides
- Logger (`ns::Logger`) for structured diagnostic messages

## Prerequisites

| Requirement | Minimum version |
|---|---|
| CUDA Toolkit | 12.0 |
| CMake | 3.18 |
| C++ compiler | C++20 |

Nucleus is currently developed and tested on Linux and Windows (MSVC). Other platforms are not officially supported.

## Installation

### Option 1 — Build and install as a standalone library

```bash
git clone https://github.com/WenchaoHuang/Nucleus.git
cd Nucleus
cmake -S . -B build
cmake --build build --config Release
cmake --install build --config Release --prefix /path/to/nucleus/install
```

Use the installed package from another CMake project. The conditional check keeps this usage compatible with both an installed package and a source checkout added with `add_subdirectory`:

```cmake
if(NOT TARGET Nucleus::nucleus)
	find_package(Nucleus CONFIG REQUIRED)
endif()

add_executable(my_app main.cpp)

target_link_libraries(my_app PRIVATE Nucleus::nucleus)
```

When Nucleus is installed to a custom prefix, pass that prefix when configuring the consumer project:

```bash
cmake -S . -B build -DCMAKE_PREFIX_PATH=/path/to/nucleus/install
```

Alternatively, point directly to the package configuration directory:

```bash
cmake -S . -B build -DNucleus_DIR=/path/to/nucleus/install/lib/cmake/Nucleus
```

### Option 2 — Embed as a Git submodule

```bash
# From your project root:
git submodule add https://github.com/WenchaoHuang/Nucleus.git third_party/nucleus
```

Then in your project's `CMakeLists.txt`:

```cmake
add_subdirectory(third_party/nucleus)
add_executable(my_app main.cpp)
target_link_libraries(my_app PRIVATE Nucleus::nucleus)
```

### CMake Options

| Option | Default | Description |
|---|---|---|
| `NUCLEUS_BUILD_SHARED_LIB` | `ON` | Build as a shared library; set to `OFF` for a static library |
| `NUCLEUS_CUDA_RUNTIME_STATIC` | `OFF` | Select static CUDA Runtime linkage for Nucleus and its tests and examples |
| `NUCLEUS_BUILD_TESTS` | `OFF` | Build the test suite (`tests/`) |
| `NUCLEUS_BUILD_EXAMPLES` | `OFF` | Build the bundled examples (`examples/`) |

Example — build in static mode with tests and examples:

```bash
cmake -B build \
  -DNUCLEUS_BUILD_SHARED_LIB=OFF \
  -DNUCLEUS_BUILD_TESTS=ON \
  -DNUCLEUS_BUILD_EXAMPLES=ON
cmake --build build
```

## Quick Start

Include the individual headers for the resources you use (see [Project Structure](#project-structure) below):

```cpp
#include <nucleus/array.h>
#include <nucleus/device.h>
#include <nucleus/runtime.h>
#include <nucleus/stream.h>
```

> **Note:** Headers that define CUDA device code (e.g. `launch_utils.cuh`) must be included only from `.cu` files compiled by `nvcc`.

### Vector Addition Example

```cu
// vector_add.cu  —  must be compiled with nvcc
#include <vector>
#include <nucleus/runtime.h>
#include <nucleus/array.h>
#include <nucleus/device.h>
#include <nucleus/device_span.h>
#include <nucleus/stream.h>
#include <nucleus/launch_utils.cuh>  // .cuh — only in .cu files

// Kernel: element-wise addition
// CUDA_for(i, count) expands to:
//   const auto i = ns::tid(); if (i >= count) return;
__global__ void add_kernel(dev::Span<int> out,
						   dev::Span<const int> x,
						   dev::Span<const int> y,
						   unsigned int count)
{
	CUDA_for(i, count);
	out[i] = x[i] + y[i];
}

int main()
{
	if (ns::Runtime::devices().empty())
		return 1;

	const int count = 1 << 20;

	// Obtain device, allocator, and default stream from the runtime singleton.
	auto * device    = ns::Runtime::device(0);
	auto   allocator = device->default_allocator();
	auto & stream    = device->default_stream();

	// Allocate typed device arrays (RAII — freed automatically).
	ns::Array<int> A(allocator, count);
	ns::Array<int> B(allocator, count);
	ns::Array<int> C(allocator, count);

	// Initialize device memory (type-safe typed fill).
	stream.fill(A.data(), 1, A.size());
	stream.fill(B.data(), 2, B.size());

	// Launch the kernel — grid size is computed with ceil_div.
	constexpr int block_size = 256;
	stream.launch(add_kernel, ns::ceil_div(count, block_size), block_size)(C, A, B, count);

	// Copy result back to host and synchronize.
	std::vector<int> host_result(count);
	stream.memcpy(host_result, C.cspan());
	stream.sync();

	return host_result.front() == 3 ? 0 : 1;
}
```

The fills, kernel, and copy are ordered on the same stream. The final `sync()` completes the copy before the host reads the result and before the arrays leave scope. Launching a kernel with a view does not transfer ownership of its storage.

### Using a Custom Allocator

```cpp
#include <nucleus/allocator.h>

class MyPoolAllocator : public ns::DeviceAllocator
{
public:
	explicit MyPoolAllocator(ns::Device * device) : ns::DeviceAllocator(device) {}

protected:
	void * do_allocate_memory(size_t bytes) override { /* pool logic */ }
	void   do_deallocate_memory(void * ptr)  override { /* pool logic */ }
};

auto myAlloc = std::make_shared<MyPoolAllocator>(device);
ns::Array<float> buf(myAlloc, 1024);
```

### Stream-ordered memory pools

Use an explicit CUDA memory pool for temporary linear storage on devices
where `ns::MemoryPool::is_supported(device)` is true. A pool allocator
retains the stream and pool through the last allocation. It works with
`Array` and `ScratchArena`. Images continue to use CUDA arrays.

```cpp
#include <nucleus/memory_pool.h>
#include <nucleus/stream.h>
#include <nucleus/array.h>

ns::MemoryPool pool(device);
pool.set_release_threshold(64 * 1024 * 1024);
auto queue = std::make_shared<ns::Stream>(device);
auto alloc = pool.create_allocator(queue);
{
	ns::Array<float> temporary(alloc, 4096);
	queue->memset(temporary.data(), 0, temporary.size_bytes());
} // Enqueues cudaFreeAsync after the memset.
queue->sync();
pool.trim_to();
```

Use the allocation stream for all work on this storage, or record and wait
on events in both directions. The consumer waits for the allocation and the
producer waits for the final consumer before freeing it. The pool does not
change the device's current CUDA pool. Inspect `used_bytes()` and
`reserved_bytes()` after synchronization to distinguish live allocations
from storage retained for reuse.

### Creating a Custom Stream

```cpp
// Non-blocking stream with default priority
ns::Stream stream(device);

// Force synchronization after every operation (debug mode)
stream.set_force_sync(true);
```

## Core Concepts

### Resource and Execution Contracts

- **Ownership and views** — `Array<T>` owns its allocation directly. `dev::Span<T>`, `dev::Span2D<T>`, `dev::Span3D<T>`, and `dev::MDSpan<T, Shape>` borrow storage. Passing or copying a view does not extend the allocation's lifetime. Images share their backing allocation, which bound textures and surfaces also retain.
- **Initialization** — Array allocations are uninitialized. Fill, copy, or write their contents before reading them. `Array<T>` does not construct or destroy individual elements.
- **Asynchronous lifetime** — Keep allocations, host transfer buffers, and texture or surface objects alive until submitted work using them has completed. RAII defines cleanup; callers must establish completion before releasing resources. Use stream or event synchronization before the host consumes asynchronous results.
- **Execution dependencies** — Operations submitted to one stream execute in order. Express dependencies between streams explicitly with events or synchronization. Kernel launches and graph execution do not infer data dependencies from pointers or views.
- **Scratch reuse** — Reuse temporary storage only when its previous and next uses are ordered. A scratch arena can serve sequential operations on one stream; use explicit dependencies or synchronization across streams. Complete outstanding uses before growing, clearing, or destroying the backing allocation.

Typed interfaces help express element types and access intent. They do not prove that a pointer is valid, that a kernel stays within bounds, or that concurrent accesses are race-free. Validate those properties in application tests and measure performance on the target workload.

### `ns::Runtime`

A process-wide singleton that initializes the CUDA runtime and enumerates all available devices.

```cpp
std::cout << ns::Runtime::devices().size() << " GPU(s) found\n";
auto * device = ns::Runtime::device(0);
```

### `ns::Device`

Wraps a physical GPU. Provides access to device properties, a default allocator, and a default stream.

```cpp
device->free_memory_size();           // bytes of free VRAM
device->properties()->name;         // device name string (cudaDeviceProp)
device->default_allocator();         // shared_ptr<DeviceAllocator>
device->default_stream();            // Stream&
device->sync();                     // wait for all work on this device
```

### `ns::Stream`

All asynchronous GPU work (kernel launches, memory copies) is submitted to a stream. Operations on a stream execute in order; streams may run concurrently with each other.

```cpp
// Kernel launch — returns Stream& for chaining
stream.launch(my_kernel, gridDim, blockDim)(arg1, arg2, …);

// Typed device-to-host copy
stream.memcpy(dst_host, src_device, count);

// Wait for all pending operations
stream.sync();

// Non-blocking completion query
bool done = stream.is_idle();
```

Use `dev::Span`, `dev::Span2D`, or `dev::Span3D` to pass the size or shape directly to stream operations. `memcpy(dst, src)` copies the entire source to the start of the destination, respecting each span's row and plane strides. The spans must have the same element type and rank. Each destination dimension must be at least as large as the corresponding source dimension, and the memory regions must not overlap.

```cpp
ns::Array<float> src(allocator, 32);
ns::Array<float> dst(allocator, 32);

stream.fill(src.span(), 1);
stream.memcpy(dst.span(), src.cspan());
stream.fill(src.subspan(0, 20), 0);
stream.memcpy(dst.subspan(10, 20), src.subspan(0, 20));
stream.sync();
```

`fill(span, value)` assigns the value to each element and requires `<nucleus/launch_utils.cuh>` in a `.cu` file. `memset(span, value)` writes the low byte of the value to every byte of the span.

For a 1D host transfer, pass a device span on one side and an `ns::Span`, `std::span`, or compatible contiguous buffer such as a `std::vector` on the other. The device span determines the element type. Both directions copy the full source range. The destination must already have enough elements.

```cpp
const std::vector<int> input = { 10, 20, 30, 40 };
ns::Array<int> buffer(allocator, input.size());
std::vector<int> output(2);

stream.memcpy(buffer.span(), input);
stream.memcpy(output, buffer.csubspan(1, 2)).sync();  // output contains 20 and 30
```

Keep both buffers alive until the copy completes. Avoid temporary host containers and initializer lists. Wait for completion before modifying the source or reading the destination.

### `ns::Array<T>` / `ns::Array2D<T>` / `ns::Array3D<T>`

Each array owns its allocation and converts implicitly to a matching device view. `Array<T>` converts to a dynamic `dev::Span<T>`, `Array2D<T>` to `dev::Span2D<T>`, and `Array3D<T>` to `dev::Span3D<T>`. Const arrays provide read-only views. Construct fixed-extent spans explicitly.

```cpp
ns::Array<float>   a1(allocator, width);
ns::Array2D<float> a2(allocator, width, height);
ns::Array3D<float> a3(allocator, width, height, depth);

dev::Span2D<float>       output = a2;
dev::Span3D<const float> input  = a3;

a1.size();            // element count
a2.width(); a2.height();
a1.data();            // raw device pointer (Type*)
a1.size_bytes();      // allocation size in bytes
```

### `ns::ScratchArena`

A reusable linear allocation arena for temporary memory. It keeps the largest reserved buffer and divides it into typed, non-owning device pointers, avoiding repeated allocations between sequential operations.

```cpp
#include <nucleus/scratch_arena.h>

size_t required_capacity = 0;
required_capacity = ns::aligned_end_offset<float>(required_capacity, count);
required_capacity = ns::aligned_end_offset<uint32_t>(required_capacity, count);

ns::ScratchArena arena(allocator);
arena.reserve(required_capacity);
arena.reuse();

auto values  = arena.allocate<float>(count);
auto indices = arena.allocate<uint32_t>(count);
```

Call `reserve()` before allocating when the required capacity may grow, then call `reuse()` at the start of each operation to make the whole buffer available again. `allocate2D()` and `allocate3D()` provide packed multidimensional temporary arrays.

Pointers returned by a scratch arena are non-owning and become invalid when the arena is reused, cleared, destroyed, or its buffer grows. For asynchronous work, reuse the same scratch arena only for operations ordered on one stream, or synchronize explicitly before reusing it across streams.

### `ns::Span<T>` — C++26 `std::span` Compatibility Patch

`ns::Span<T, Extent>` is a host-only patch aligned with C++26 `std::span`. Nucleus currently targets C++20, so this wrapper backports the C++26 `std::initializer_list` constructor for read-only spans while preserving the standard span interface. Mutable element types are exact aliases of the corresponding `std::span`, so existing APIs and type traits continue to work unchanged:

The host-side implementation intentionally uses `std::span` rather than `ns::dev::Span`. Standard span types are more consistently recognized by debuggers, which makes host-side values easier to inspect and troubleshoot. `ns::dev::Span<T>` remains the separate device-side view intended for CUDA code.

```cpp
#include <nucleus/span.h>

int values[] = { 1, 2, 3, 4 };
ns::Span<int> mutableValues(values);       // exactly std::span<int>
ns::Span<int, 4> fixedValues(values);      // exactly std::span<int, 4>
```

Const element types use a small adapter derived from `std::span<const T, Extent>`. It inherits the standard constructors and adds the C++26 `std::initializer_list` constructor for concise function calls:

```cpp
int sum(ns::Span<const int> values);

int result = sum({ 1, 2, 3, 4 });
```

> [!WARNING]
> An initializer-list backing array follows the lifetime of its `std::initializer_list` object. A braced temporary normally lives only until the end of the full expression. Passing it directly to a function is valid, but storing or returning the resulting span leaves a dangling view:
>
> ```cpp
> auto dangling = ns::Span<const int>{ 1, 2, 3 }; // Do not store this span.
> ```

Because `Span` selects its implementation through a type trait, template arguments must be written explicitly; `std::span` deduction guides are not available. Use `ns::as_bytes()` when a read-only byte view is needed. CUDA device code should continue to use `ns::dev::Span<T>` from `<nucleus/device_span.h>`.

### `ns::dev::Span<T>` — Device-Side Contiguous View

`ns::dev::Span<T, Extent>` is a lightweight, non-owning view designed primarily for passing contiguous device memory into CUDA kernels and device-callable functions. Its operations are host/device callable where needed for construction and testing, but unlike the host-only `ns::Span`, it is part of the device-side API and does not own the underlying storage. Its mutable and read-only forms are intentionally represented as separate types: `ns::dev::Span<T, Extent>` inherits from `ns::dev::Span<const T, Extent>`. This preserves mutable element access for the former while allowing it to be passed to APIs that accept a const view. The split also keeps `T` available for implicit template argument deduction through the const-view interface:

```cu
template<typename Type>
NS_CUDA_CALLABLE void inspect(ns::dev::Span<const Type> values)
{
	// read-only access to values
}

__global__ void kernel(ns::dev::Span<int> values)
{
	inspect(values); // Type is deduced as int; values is viewed as const
}
```

Use `ns::as_writable_bytes()` only with mutable, non-volatile spans. `ns::as_bytes()` provides a read-only byte view for non-volatile spans.

### `ns::dev::MDSpan`

Use `<nucleus/device_mdspan.h>` to pass multidimensional views to CUDA kernels. `Array2D::mdspan()` uses `(y, x)` order and `Array3D::mdspan()` uses `(z, y, x)`. A const array returns a view of const elements. The view borrows the allocation and keeps its original shape after a reshape.

```cu
using Shape = dev::DExtents<size_t, 2>;

__global__ void scale(dev::MDSpan<float, Shape> values)
{
	CUDA_for(i, values.size());
	values(i / values.extent(1), i % values.extent(1)) *= 2.0f;
}
```

Pass `array.mdspan()` to `scale` and keep the allocation alive until the kernel completes. Use `dev::Extents<size_t, ns::dynamic_extent, 3>` for a runtime row count and three fixed columns.

The default `dev::LayoutRight` makes the last index contiguous. `dev::LayoutLeft` makes the first index contiguous. For pitched storage, supply strides in elements to `dev::LayoutStride`. A two-row, three-column view with strides `{ 5, 1 }` has six logical elements (`size()`) and spans eight storage locations (`mapping().required_span_size()`).

### `dev::Span<T>`, `dev::Span2D<T>` and `dev::Span3D<T>`

Include `<nucleus/device_span.h>` for one-dimensional `dev::Span<T, Extent>`. Include `<nucleus/device_mdspan.h>` for the packed multidimensional spans. Each view borrows its storage, and the allocation must remain alive until all kernels using it have completed.

```cu
__global__ void copy_plane(dev::Span2D<float> output, dev::Span3D<const float> input, size_t z)
{
	CUDA_for(i, output.size());
	const auto y = i / output.width();
	const auto x = i % output.width();

	output[y][x] = input[z][y][x];
}
```

The dimension constructors take width, height, then depth. Indices are applied in memory order `[z][y][x]`, with width varying fastest. `size()` counts elements. `pitch()` returns the row pitch in bytes. `bytes()` and `size_bytes()` return the full packed storage size.

Use `Array2D::span()` and `Array3D::span()` for mutable views. Use `cspan()`, or call `span()` on a const array, for read-only views. Use `array.mdspan()` when the generic `MDSpan` mapping and named multidimensional indices are needed. `dev::Span2D<T>` can convert explicitly to `dev::Span<T>` to view its packed rows as a flat sequence. `ns::span_cast<T>()` preserves dimensions and const qualification and requires matching element sizes and alignments.

### Kernel Launch Helpers (`.cuh`, CUDA only)

Include `<nucleus/launch_utils.cuh>` in `.cu` files to access:

| Symbol | Description |
|---|---|
| `ns::ceil_div(x, y)` | Ceiling integer division — use for computing grid dimensions |
| `ns::align_up(x, alignment)` | Round up to the nearest multiple of `alignment` |
| `ns::tid()` | Global 1-D thread index (`blockDim.x * blockIdx.x + threadIdx.x`) |
| `CUDA_for(i, n)` | Declare `i = tid()` and early-return if `i >= n` |
| `NS_BOUNDS_CHECK(i, n)` | Same as `CUDA_for` (uppercase alias) |

### `ns::Event` and `ns::Graph`

```cpp
// Event-based synchronization and timing
ns::Event event(device);
stream.record(event);
event.sync();

// CUDA graph — automatically caches topology and updates parameters
ns::Graph graph;
graph.restart();
auto dep = graph.launch(my_kernel, grid, block)(args...);
graph.memcpy(host_data, device_data, count, { dep });
graph.execute(&stream);
```

Call `execute(&stream)` again to replay the recorded graph. To change arguments or dependencies, call `restart()` and record the next sequence before executing it. An unchanged graph reuses its executable. Parameter changes use CUDA graph updates when possible. Passing a stream to `restart(&stream)` submits operations immediately until the next `restart()`.

### Images, Textures, and Surfaces

Nucleus separates texture memory (the backing storage) from the sampling/access objects:

- **Image** — a lightweight value object backed by shared RAII-managed CUDA array storage (analogous to a GPU texture buffer). Copying an Image shares its device allocation.
- **Texture** — a read-only, hardware-sampled view of an Image. Passed to kernels as a `dev::Tex*<T>` handle.
- **Surface** — a read-write view of an Image. Passed to kernels as a `dev::Surf*<T>` handle.

Nucleus always creates CUDA arrays with surface load/store support enabled. This deliberately avoids an opt-in constructor flag: an `Image` can be bound to a `Surface` whenever the workflow needs it, without having to predict that requirement at allocation time. The capability has negligible performance impact for the supported image types, so Nucleus favors this simpler, consistent API.

Images, textures, and surfaces use value-oriented host APIs. Pass an Image instance directly when constructing a `Texture*` or `Surface*`; the bound object retains shared ownership of the underlying CUDA allocation, so the original Image variable does not need to outlive it. Images can be tested for validity with `operator bool()`, and their native CUDA handles are available through `handle()`.

Mipmapped `Image*Lod<T>` objects own all mip levels through the same shared resource. Use `num_levels()` to query the number of levels and `level(i)` to obtain a lightweight, strongly typed Image view for level `i`. The returned view can be passed directly to a matching surface or used independently while keeping the complete mipmapped allocation alive:

```cpp
ns::Image2DLod<float4> image_lod(allocator, width, height, 4);
ns::Image2D<float4> level1 = image_lod.level(1);
ns::Surface2D<float4> surface(level1);
```

The table below lists all available Image, Texture, and Surface type combinations:

| Dimensionality | Image (host) | Texture (host → device) | Surface (host → device) |
|---|---|---|---|
| 1-D | `Image1D<T>` | `Texture1D<T>` → `dev::Tex1D<T>` | `Surface1D<T>` → `dev::Surf1D<T>` |
| 2-D | `Image2D<T>` | `Texture2D<T>` → `dev::Tex2D<T>` | `Surface2D<T>` → `dev::Surf2D<T>` |
| 3-D | `Image3D<T>` | `Texture3D<T>` → `dev::Tex3D<T>` | `Surface3D<T>` → `dev::Surf3D<T>` |
| Cubemap | `ImageCube<T>` | `TextureCube<T>` → `dev::TexCube<T>` | `SurfaceCube<T>` → `dev::SurfCube<T>` |
| 1-D layered | `Image1DLayered<T>` | `Texture1DLayered<T>` → `dev::Tex1DLayered<T>` | `Surface1DLayered<T>` → `dev::Surf1DLayered<T>` |
| 2-D layered | `Image2DLayered<T>` | `Texture2DLayered<T>` → `dev::Tex2DLayered<T>` | `Surface2DLayered<T>` → `dev::Surf2DLayered<T>` |
| Cubemap layered | `ImageCubeLayered<T>` | `TextureCubeLayered<T>` → `dev::TexCubeLayered<T>` | `SurfaceCubeLayered<T>` → `dev::SurfCubeLayered<T>` |
| 1-D mipmapped | `Image1DLod<T>` | `Texture1DLod<T>` → `dev::Tex1DLod<T>` | — |
| 2-D mipmapped | `Image2DLod<T>` | `Texture2DLod<T>` → `dev::Tex2DLod<T>` | — |
| 3-D mipmapped | `Image3DLod<T>` | `Texture3DLod<T>` → `dev::Tex3DLod<T>` | — |
| Cubemap mipmapped | `ImageCubeLod<T>` | `TextureCubeLod<T>` → `dev::TexCubeLod<T>` | — |
| 1-D layered mipmapped | `Image1DLayeredLod<T>` | `Texture1DLayeredLod<T>` → `dev::Tex1DLayeredLod<T>` | — |
| 2-D layered mipmapped | `Image2DLayeredLod<T>` | `Texture2DLayeredLod<T>` → `dev::Tex2DLayeredLod<T>` | — |
| Cubemap layered mipmapped | `ImageCubeLayeredLod<T>` | `TextureCubeLayeredLod<T>` → `dev::TexCubeLayeredLod<T>` | — |

`image.data()` returns an `ImagePtr<T>` (defined in `<nucleus/image_ptr.h>`) at the image origin. Calling `data()` on a const image or `cdata()` on any image gives a read-only `ImagePtr<const T>`. Keep the image alive until the stream finishes using it.

`offset(x, y, z)` and `operator+` return a new image pointer with the same texel type. `operator+=` advances the current position. Image coordinates and copy widths are in texels, while linear memory pitches are in bytes.

```cpp
// Copy a rectangle between two images, starting at different positions.
stream.memcpy_2d(dst.data().offset(4, 8), src.cdata().offset(2, 3), width, height);
```

Use `ptr.handle` or `static_cast<cudaArray_t>(ptr)` when a CUDA API needs the native handle. The handle alone does not include the position.

**Typical usage pattern:**

```cpp
#include <nucleus/image_2d.h>
#include <nucleus/texture.h>
#include <nucleus/sampler.h>

// 1. Allocate image memory (CUDA array on the device).
ns::Image2D<float4> image(device->default_allocator(), width, height);

// 2. Upload a packed host image to the CUDA array.
stream.memcpy_2d(image.data(), host_pixels.data(), width * sizeof(float4), width, height);

// 3. Create a texture bound to the image.
ns::Sampler sampler;                           // default: linear filter, clamp
ns::Texture2D<float4> tex(image, sampler);

// 4. Pass the device-side handle to a kernel.
stream.launch(my_kernel, grid, block)(tex.handle(), width, height);
```

```cu
// Device side (in .cu):
__global__ void my_kernel(dev::Tex2D<float4> tex, int width, int height)
{
	CUDA_for(tid, width * height);
	float u = (tid % width + 0.5f) / width;
	float v = (tid / width + 0.5f) / height;
	float4 color = tex.fetch(u, v);   // hardware-interpolated sample
	// ...
}
```

## Project Structure

```
Nucleus/
├── include/nucleus/        # Public headers (add to your include path)
│   ├── version.h           # ns::Version (major/minor/patch value)
│   ├── runtime.h           # ns::Runtime  (device enumeration, singleton)
│   ├── device.h            # ns::Device   (GPU handle, properties, allocator)
│   ├── stream.h            # ns::Stream   (async work, kernel launch, memcpy)
│   ├── event.h             # ns::Event, ns::TimedEvent
│   ├── graph.h             # ns::Graph    (CUDA graph with auto-caching)
│   ├── allocator.h         # ns::Allocator, DeviceAllocator, HostAllocator
│   ├── span.h              # ns::Span<T> (C++26 std::span compatibility patch)
│   ├── device_span.h       # ns::dev::Span<T> (device-side contiguous view)
│   ├── device_mdspan.h     # dev::MDSpan, dev::Span2D<T>, dev::Span3D<T>
│   ├── scratch_arena.h     # ns::ScratchArena (reusable temporary memory)
│   ├── array.h          	# ns::Array<T>
│   ├── array_2d.h          # ns::Array2D<T>
│   ├── array_3d.h          # ns::Array3D<T>
│   ├── device_texture.h    # dev::Tex1D/2D/3D/Cube<T> (device-side sampling)
│   ├── device_surface.h    # dev::Surf1D/2D/3D/Cube<T> (device-side r/w)
│   ├── texture.h           # ns::Texture1D/2D/3D/Cube<T> (host wrapper)
│   ├── surface.h           # ns::Surface1D/2D/3D/Cube<T> (host wrapper)
│   ├── image_*.h           # ns::Image1D/2D/3D/Cube/Layered/Lod<T>
│   ├── format.h            # ns::Format  (texel format enum)
│   ├── sampler.h           # ns::Sampler (texture sampler configuration)
│   ├── logger.h            # ns::Logger
│   ├── scoped_timer.h      # ns::ScopedTimer
│   ├── launch_utils.cuh    # Kernel helpers — include in .cu files only
│   ├── fwd.h               # Forward declarations for all public types
│   └── macros.h            # Compiler/platform macros (NS_API, NS_CUDA_CALLABLE, …)
├── src/                    # Library implementation (.cpp / .cu)
├── examples/               # Standalone example programs
│   ├── customized_allocator/   Custom allocator implementation
│   ├── default_allocator/      Allocation without explicit allocator arguments
│   ├── customized_pixel_type/  Struct-based pixel types in kernels
│   ├── dynamic_texture/        Dynamic texture creation and binding
│   ├── julia_set/              GPU fractal rendering
│   ├── multi_gpu/              Multi-GPU workload distribution
│   ├── pinned_memory/          Page-locked (pinned) host memory
│   ├── random_access/          Texture-based random access
│   ├── scratch_arena/          Reusable temporary memory
│   └── silicon/                GPU particle animation and video export
├── tests/                  # Unit and integration tests
├── cmake/                  # CMake helper scripts and export headers
└── CMakeLists.txt
```

## Building and Running Tests

Enable the test suite by passing `-DNUCLEUS_BUILD_TESTS=ON` at configure time:

```bash
cmake -B build -DNUCLEUS_BUILD_TESTS=ON
cmake --build build
cd build && ctest --output-on-failure
```

Test source files are in `tests/`. CPU-only tests use `.cpp` and CUDA tests use `.cu`.

## Building and Running Examples

```bash
cmake -B build -DNUCLEUS_BUILD_EXAMPLES=ON
cmake --build build
# Run a cross-platform example:
./build/examples/customized_allocator/customized_allocator
```

The [Silicon-28 example](examples/silicon) renders still frames on Linux and Windows and opens a live preview on Windows. The documentation draws the same scene in the browser with WebGL 2. See [Examples](https://wenchaohuang.github.io/nucleus/guide/examples.html#silicon-28) for build and video export instructions.

> **Note:** The windowed examples `julia_set`, `multi_gpu` and `dynamic_texture` are currently supported on **Windows only**.

## License

Nucleus is distributed under the terms of the [MIT License](LICENSE).
