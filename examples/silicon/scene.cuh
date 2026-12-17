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
#pragma once

#ifdef _WIN32
	#define NOMINMAX
	#include "../example_window.h"
#else
	#include <vector_types.h>
	using ColorRGB = uchar4;
#endif

#include <nucleus/device_span.h>
#include <nucleus/device_mdspan.h>
#include <nucleus/device_surface.h>
#include <nucleus/device_texture.h>
#include <nucleus/launch_utils.cuh>


constexpr float tau = 6.28318530718f;
constexpr int width = 1536, height = 768;
constexpr int nucleon_count = 28, electron_count = 14;
constexpr float nucleon_radius = 0.096f;
constexpr int samples_per_strand = 2048;
constexpr int samples_per_track = 16 * samples_per_strand;
constexpr int dust_count = 12288;


__device__ float3 operator+(float3 a, float3 b) { return { a.x + b.x, a.y + b.y, a.z + b.z }; }
__device__ float3 operator-(float3 a, float3 b) { return { a.x - b.x, a.y - b.y, a.z - b.z }; }
__device__ float3 operator*(float3 a, float b) { return { a.x * b, a.y * b, a.z * b }; }
__device__ float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }


__device__ void rotate(float & x, float & y, float angle)
{
	const float c = cosf(angle), s = sinf(angle);
	const float u = x * c - y * s;
	y = x * s + y * c;
	x = u;
}


// A fixed seed for each particle keeps its brightness and position coherent across frames.
__device__ float random01(unsigned int seed)
{
	seed ^= seed >> 16;
	seed *= 0x7feb352d;
	seed ^= seed >> 15;
	seed *= 0x846ca68b;
	seed ^= seed >> 16;
	return (seed >> 8) * 0x1p-24f;
}


__device__ float noise(float x, float y)
{
	const float i = floorf(x), j = floorf(y);
	const unsigned int n = unsigned(int(i)) + unsigned(int(j)) * 65537u;
	x -= i;
	y -= j;
	x *= x * (3.0f - 2.0f * x);
	y *= y * (3.0f - 2.0f * y);
	const float a = random01(n) * (1.0f - x) + random01(n + 1) * x;
	const float b = random01(n + 65537) * (1.0f - x) + random01(n + 65538) * x;
	return a * (1.0f - y) + b * y;
}


// Staggered contact pads and traces on the silicon backdrop.
__device__ float3 traces(float x, float y, float phase)
{
	const float u = 2.0f - fabsf(x);
	const float offset = x < 0 ? 0.12f : 0.27f;
	const float h = fabsf(y) + fminf(0.32f, fmaxf(u - offset, 0.0f));
	const int lane = int(h * 22.0f);
	const unsigned int seed = lane + (x < 0 ? 67 : 0) + (y < 0 ? 211 : 0);
	const float end = 0.22f + 0.92f * random01(2 * seed);
	const float v = h - (lane + 0.5f) / 22.0f;
	const float fade = __saturatef(2.8f * (h - 0.43f)) * __saturatef(1.2f - u);
	const float pulse = powf(__saturatef(cosf(phase - 5.0f * u + seed * 3.2f)), 12.0f);
	const float line = u < end ? expf(-157000.0f * v * v) : 0.0f;
	const float pad = expf(-20000.0f * ((u - end) * (u - end) + v * v));
	const float power = (line + pad * 4.5f) * (0.013f + 0.061f * pulse);
	return float3{ 0.035f, 0.66f, 0.76f } * (power * fade * random01(2 * seed + 1));
}


__device__ float3 atmosphere(float x, float y, float phase)
{
	const float r2 = x * x + y * y;
	float u = 1.7f * x + 0.11f * cosf(phase);
	float v = 4.0f * y - 0.68f * x + 0.13f * sinf(phase);
	float haze = 0.0f;
	float scale = 0.59f;
	for (int i = 0; i < 6; ++i)
	{
		const float n = noise(u, v);
		haze += scale * n;
		rotate(u, v, 0.8f);
		u = 2.06f * u + n;
		v = 2.06f * v - n;
		scale *= 0.53f;
	}
	const float warmth = __saturatef(0.22f - 0.49f * x - 0.47f * y);
	const float3 mist = float3{ 0.009f, 0.23f, 0.41f } * (1.0f - warmth)
		+ float3{ 0.31f, 0.062f, 0.022f } * warmth;
	const float gas = 0.15f + 3.5f * haze * haze * haze;
	const float falloff = 1.9f * expf(-14.0f * r2) + 0.094f * expf(-1.8f * r2) + 0.018f * expf(-0.47f * r2);
	return float3{ 0.00023f, 0.00049f, 0.00185f } + mist * (gas * falloff) + traces(x, y, phase);
}


// A central tetrahedron and the 24 signed permutations of (0, a, b).
// Each group of four contains two protons and two neutrons.
__device__ float3 nucleon(int i, float phase)
{
	const float u = (i & 1) ? 1.0f : -1.0f;
	const float v = (i & 2) ? 1.0f : -1.0f;
	const float a = 0.13f * u;
	const float b = 0.26f * v;
	float3 p;
	switch (i / 4)
	{
		case 0: p = { 0, a, b }; break;
		case 1: p = { 0, b, a }; break;
		case 2: p = { a, 0, b }; break;
		case 3: p = { b, 0, a }; break;
		case 4: p = { a, b, 0 }; break;
		case 5: p = { b, a, 0 }; break;
		default: p = float3{ u, v, u * v } * 0.068f; break;
	}
	rotate(p.y, p.z, 0.33f);
	rotate(p.x, p.z, phase + 0.55f);
	rotate(p.y, p.z, 0.37f + 0.17f * sinf(phase));
	return p;
}


__device__ float3 normalized(float3 v)
{
	return v * rsqrtf(dot(v, v));
}


__device__ float3 pigment(int i)
{
	return ((i ^ (i >> 1) ^ (i >> 2)) & 1) ? float3{ 1.0f, 0.096f, 0.005f } : float3{ 0.002f, 0.37f, 0.76f };
}


__device__ float3 shade(int id, float3 point, float3 normal, float phase)
{
	const float3 dye = pigment(id);
	const float3 reflection = normal * (2.0f * normal.z) - float3{ 0, 0, 1 };
	const float3 key = normalized(float3{ -0.33f, 0.58f, 0.38f } - point);
	const float3 back = normalized(float3{ 0.47f, 0.24f, 0.02f } - point);

	// Neighboring spheres block incident light and reflect colored crescents.
	float visibility = 1.0f;
	float3 bounce{};
	for (int j = 0; j < nucleon_count; ++j)
	{
		if (j == id)
			continue;
		const float3 d = nucleon(j, phase) - point;
		const float inv = rsqrtf(dot(d, d));
		const float facing = __saturatef(dot(normal, d) * inv);
		const float solid_angle = nucleon_radius * nucleon_radius * inv * inv;
		visibility *= 1.0f - facing * solid_angle;
		const float cos_r = __saturatef(dot(reflection, d) * inv);
		const float edge = 1.0f - cos_r * cos_r - solid_angle;
		bounce = bounce + pigment(j) * (cos_r * facing * expf(-20.0f * fabsf(edge)));
	}

	// Keep the fine-grained, luminous surface pattern fixed to each rotating sphere.
	float3 p = normal;
	rotate(p.y, p.z, -0.37f - 0.17f * sinf(phase));
	rotate(p.x, p.z, -phase - 0.55f);
	p = p * 3.0f + float3{ float(id), 0, 0 };
	float turbulence = 0;
	for (int i = 0; i < 4; ++i)
	{
		const float a = noise(p.x, p.y) - 0.5f;
		const float b = noise(p.y, p.z) - 0.5f;
		const float c = noise(p.z, p.x) - 0.5f;
		turbulence += (a + b + c) / (i + 1);
		p = p * 2.3f + float3{ b, c, a } * 2.0f;
	}
	const float vein = expf(-19.0f * fabsf(turbulence - 0.22f));
	const float edge = __saturatef(1.0f - normal.z);
	const float diffuse = __saturatef(dot(normal, key));
	const float light = __saturatef(dot(reflection, key));
	const float core = __saturatef(0.62f - 3.3f * dot(point, normal));
	const float corona = powf(__saturatef(dot(normal, back)), 5.0f);
	const float heat = 0.029f + 0.55f * diffuse * diffuse + 2.4f * edge * edge + 2.0f * core;
	const float glow = 0.20f + 0.91f * fabsf(turbulence) + 1.1f * vein;
	float3 color = dye * (heat * glow + 0.012f);
	color = color + float3{ 0.16f, 0.71f, 1.0f } * (1.7f * corona + 0.17f * powf(light, 5.0f));
	color = color + float3{ 1.0f, 0.96f, 0.80f } * (7.5f * powf(light, 145.0f) + 0.65f * powf(light, 32.0f));
	color = color + bounce * (0.18f + 1.2f * edge);
	const float energy = 6.4f * powf(edge, 3.8f) + 2.3f * powf(core, 4.0f);
	return color * visibility + dye * (0.001f + energy * (0.24f + 0.75f * glow));
}


// Orthographic camera looking down -Z. The last channel holds the nearest surface depth.
__global__ void draw_nucleus(dev::Span2D<float4> scene, float phase)
{
	const int x = blockIdx.x * blockDim.x + threadIdx.x;
	const int y = blockIdx.y * blockDim.y + threadIdx.y;
	if (x >= width || y >= height)
		return;

	const float u = (2 * x + 1 - width) / float(height);
	const float v = (height - 2 * y - 1) / float(height);
	float3 color = atmosphere(u, v, phase);
	float depth = -4.0f;
	int id = -1;

	if (u * u + v * v < 0.16f)
	{
		for (int i = 0; i < nucleon_count; ++i)
		{
			const float3 center = nucleon(i, phase);
			const float dx = u - center.x, dy = v - center.y;
			const float d = nucleon_radius * nucleon_radius - dx * dx - dy * dy;
			if (d > 0.0f && center.z + sqrtf(d) > depth)
			{
				depth = center.z + sqrtf(d);
				id = i;
			}
		}
	}
	if (id >= 0)
	{
		const float3 point{ u, v, depth };
		const float3 n = (point - nucleon(id, phase)) * (1.0f / nucleon_radius);
		color = shade(id, point, n, phase);
	}
	scene(y, x) = { color.x, color.y, color.z, depth };
}


// Integrate a small Gaussian footprint. Atomic sums preserve light where tracks overlap.
__device__ void splat(dev::Span2D<float4> scene, float3 p, float3 light, float sigma)
{
	const float u = 0.5f * (width - 1 + height * p.x);
	const float v = 0.5f * (height - 1 - height * p.y);
	const int reach = int(4.0f * sigma + 0.5f);
	const float k = -0.5f / (sigma * sigma);
	for (int y = int(v + 0.5f) - reach; y <= int(v + 0.5f) + reach; ++y)
		for (int x = int(u + 0.5f) - reach; x <= int(u + 0.5f) + reach; ++x)
		{
			if (unsigned(x) >= width || unsigned(y) >= height)
				continue;
			auto & pixel = scene(y, x);
			if (p.z <= pixel.w)
				continue;
			const float r2 = (x - u) * (x - u) + (y - v) * (y - v);
			const float w = fmaxf(0.0f, expf(k * r2) - 0.00034f);
			atomicAdd(&pixel.x, w * light.x);
			atomicAdd(&pixel.y, w * light.y);
			atomicAdd(&pixel.z, w * light.z);
		}
}


struct Orbit
{
	int electrons;
	float radius, eccentricity;
	float inclination, angle;
	float turns, start;
	float3 color;
};


// Silicon's 2, 8 and 4 electrons follow illustrative paths in the three planes of the logo.
// Scale the semi-major axes by |turns|^(-2/3) to close all three paths in one loop.
constexpr float outer = 1.64f;
__constant__ Orbit orbits[] = {
	{ 2, outer * 0.480750f, 0.065f, -0.96f, 0.805f,  3, 0.80f, { 1.000f, 0.30f, 0.037f } },
	{ 8, outer * 0.629961f, 0.073f, -1.05f, 2.402f, -2, 4.17f, { 0.080f, 0.36f, 1.000f } },
	{ 4, outer,             0.032f,  1.33f, 0.130f,  1, 2.85f, { 0.012f, 1.00f, 0.680f } }
};


// Solve Kepler's equation E - e sin(E) = M for a uniformly advancing mean anomaly.
__device__ float3 position(const Orbit & orbit, float mean, float phase)
{
	const float a = orbit.radius, e = orbit.eccentricity;
	float E = mean;
	for (int i = 0; i < 3; ++i)
		E -= (E - e * sinf(E) - mean) / (1.0f - e * cosf(E));
	float3 p{ a * (cosf(E) - e), a * sqrtf(1.0f - e * e) * sinf(E), 0 };
	rotate(p.y, p.z, orbit.inclination);
	rotate(p.x, p.y, orbit.angle);
	rotate(p.x, p.z, 0.085f * sinf(phase));
	rotate(p.y, p.z, 0.072f * cosf(phase));
	rotate(p.x, p.y, 0.05f * sinf(phase));
	return p;
}


__global__ void draw_tracks(dev::Span2D<float4> scene, float phase)
{
	CUDA_for(tid, electron_count * samples_per_track);
	const int electron = tid / samples_per_track;
	const int shell = electron < 2 ? 0 : electron < 10 ? 1 : 2;
	const Orbit & orbit = orbits[shell];
	const float spacing = tau / orbit.electrons;
	const float head = orbit.start + electron * spacing + orbit.turns * phase;
	const float size = shell == 0 ? 0.91f : shell == 1 ? 0.64f : 1.05f;

	const int i = tid % samples_per_track;
	const int strand = i / samples_per_strand;
	const float t = (i % samples_per_strand) / float(samples_per_strand);
	const float mean = head - copysignf(1.35f * spacing * t, orbit.turns);
	float3 p = position(orbit, mean, phase);
	const float fade = (1.0f - t) * (1.0f - t) * (1.3f + 2.9f * expf(-t * 28.0f));

	// Integrate a short exposure around the head of each trail.
	if (i < 7)
	{
		const float offset = (i - 3) * 0.0012f * orbit.turns;
		const float3 center = position(orbit, head + offset, phase);
		splat(scene, center, orbit.color * 18.0f, 3.1f * size);
		if (i == 3)
		{
			splat(scene, center, orbit.color * 1.3f, 9.0f * size);
			splat(scene, center, orbit.color * 0.16f, 22.0f * size);
		}
		return;
	}

	float energy = 0.85f;
	float sigma = 0.50f;
	if (strand > 0 && strand < 5)
	{
		// Thin filaments fan out along the exposure.
		const float wave = 11.0f * t + strand * 1.59f + electron;
		rotate(p.x, p.z, size * 0.04f * sinf(wave) * t);
		rotate(p.y, p.z, size * 0.058f * cosf(wave) * t);
		energy = 0.20f;
	}
	else if (strand >= 5)
	{
		// Tracers scatter around the path, with a few bright grains in the tail.
		const float r = random01(4 * tid);
		const float spread = (0.009f + 0.17f * size * sqrtf(t)) * r * r;
		const float phi = tau * random01(4 * tid + 1);
		p.x += spread * cosf(phi);
		p.y += spread * sinf(phi);
		energy = 0.011f + 1.86f * powf(random01(4 * tid + 2), 46.0f);
		sigma = 0.45f + 0.55f * random01(4 * tid + 3);
	}

	const float focus = 0.875f + 0.235f * p.z;
	energy *= orbit.radius * spacing * 0.41f;
	splat(scene, p, orbit.color * (energy * fade * focus * focus), sigma / focus);
}


__global__ void draw_dust(dev::Span2D<float4> scene, float phase)
{
	CUDA_for(i, dust_count);
	const float r = random01(6 * i);
	const float phi = tau * random01(6 * i + 1);
	const float z = 2.0f * random01(6 * i + 2) - 1.0f;
	const float rho = sqrtf(1.0f - z * z);
	float3 p{ rho * cosf(phi), rho * sinf(phi), z };
	p = p * (0.31f + 2.55f * r * r);
	rotate(p.x, p.z, r < 0.32f ? phase : 0.11f * sinf(phase + phi));
	const float3 hue = random01(6 * i + 3) < 0.42f ? float3{ 1.0f, 0.34f, 0.08f } : float3{ 0.10f, 0.64f, 1.0f };
	const float energy = 0.00035f + 0.32f * powf(random01(6 * i + 4), 12.0f);
	const float sigma = 0.35f + 0.4f * random01(6 * i + 5) + 0.89f * p.z * p.z;
	splat(scene, p, hue * (energy * (p.z > 0.2f ? 0.17f : 1.0f) / (sigma * sigma)), sigma);
}


// Store the average radiance of each 4 by 4 tile in a filterable CUDA image.
__global__ void downsample(dev::Span2D<const float4> scene, dev::Surf2D<float4> glow)
{
	const int x = blockIdx.x * blockDim.x + threadIdx.x;
	const int y = blockIdx.y * blockDim.y + threadIdx.y;
	if (x >= width / 4 || y >= height / 4)
		return;

	float3 sum{};
	for (int j = 0; j < 4; ++j)
		for (int i = 0; i < 4; ++i)
		{
			const float4 s = scene(4 * y + j, 4 * x + i);
			sum = sum + float3{ s.x, s.y, s.z };
		}
	sum = sum * (1.0f / 16);
	glow.write({ sum.x, sum.y, sum.z, 0.0f }, x, y);
}


__device__ unsigned char display(float x)
{
	return static_cast<unsigned char>(255.0f * sqrtf(x / (x + 0.72f)) + 0.5f);
}


__global__ void develop(dev::Span2D<const float4> scene, dev::Tex2D<float4> glow, dev::Span<ColorRGB> frame)
{
	const int x = blockIdx.x * blockDim.x + threadIdx.x;
	const int y = blockIdx.y * blockDim.y + threadIdx.y;
	if (x >= width || y >= height)
		return;

	const float4 s = scene(y, x);
	float3 color{ s.x, s.y, s.z };
	for (int j = -3; j <= 3; ++j)
		for (int i = -3; i <= 3; ++i)
		{
			const float u = (x + 0.5f + i * 4.2f) / width;
			const float v = (y + 0.5f + j * 4.2f) / height;
			const float4 g = glow.fetch(u, v);
			color = color + float3{ g.x, g.y, g.z } * (0.035f * expf(-0.27f * (i * i + j * j)));
		}

	// The window's DIB and the offline encoder both consume BGRA bytes.
	frame[y * width + x] = { display(color.z), display(color.y), display(color.x), 255 };
}
