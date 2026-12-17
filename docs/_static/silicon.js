// WebGL 2 preview of examples/silicon/scene.cuh. The poster stays under the canvas.
(() => {
	const player = document.querySelector(".atom-player");
	if (!player) return;

	const canvas = document.createElement("canvas");
	const gl = canvas.getContext("webgl2", { alpha: false, antialias: false, depth: false });
	if (!gl || !(gl.getExtension("EXT_color_buffer_float") || gl.getExtension("EXT_color_buffer_half_float"))) return;

	const shared = `
uniform float phase;

mat2 rotate(float angle) {
	float c = cos(angle), s = sin(angle);
	return mat2(c, s, -s, c);
}

float random01(uint seed) {
	seed ^= seed >> 16;
	seed *= 0x7feb352du;
	seed ^= seed >> 15;
	seed *= 0x846ca68bu;
	seed ^= seed >> 16;
	return float(seed >> 8) / 16777216.0;
}
`;

	const screen = `
out vec2 uv;
void main() {
	uv = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
	gl_Position = vec4(2.0 * uv - 1.0, 0, 1);
}
`;

	const nucleus = shared + `
in vec2 uv;
out vec4 color;
const float radius = 0.096;

float saturate(float x) { return clamp(x, 0.0, 1.0); }

float noise2D(vec2 p) {
	ivec2 cell = ivec2(floor(p));
	uint n = uint(cell.x) + uint(cell.y) * 65537u;
	vec2 f = smoothstep(0.0, 1.0, fract(p));
	return mix(mix(random01(n), random01(n + 1u), f.x),
		mix(random01(n + 65537u), random01(n + 65538u), f.x), f.y);
}

vec3 traces(vec2 p) {
	float u = 2.0 - abs(p.x);
	float h = abs(p.y) + clamp(u - (p.x < 0.0 ? 0.12 : 0.27), 0.0, 0.32);
	float lane = floor(h * 22.0);
	uint seed = uint(lane) + (p.x < 0.0 ? 67u : 0u) + (p.y < 0.0 ? 211u : 0u);
	float end = 0.22 + 0.92 * random01(2u * seed);
	float v = h - (lane + 0.5) / 22.0;
	float fade = saturate(2.8 * (h - 0.43)) * saturate(1.2 - u);
	float pulse = pow(saturate(cos(phase - 5.0 * u + float(seed) * 3.2)), 12.0);
	float line = u < end ? exp(-157000.0 * v * v) : 0.0;
	float pad = exp(-20000.0 * ((u - end) * (u - end) + v * v));
	return vec3(0.035, 0.66, 0.76) * (line + 4.5 * pad) * (0.013 + 0.061 * pulse)
		* fade * random01(2u * seed + 1u);
}

vec3 atmosphere(vec2 p) {
	vec2 q = vec2(1.7 * p.x + 0.11 * cos(phase), 4.0 * p.y - 0.68 * p.x + 0.13 * sin(phase));
	float haze = 0.0, scale = 0.59;
	for (int i = 0; i < 6; i++) {
		float n = noise2D(q);
		haze += scale * n;
		q = 2.06 * (rotate(0.8) * q) + vec2(n, -n);
		scale *= 0.53;
	}
	float warmth = saturate(0.22 - dot(p, vec2(0.49, 0.47)));
	vec3 mist = mix(vec3(0.009, 0.23, 0.41), vec3(0.31, 0.062, 0.022), warmth);
	float falloff = dot(vec3(1.9, 0.094, 0.018), exp(-dot(p, p) * vec3(14.0, 1.8, 0.47)));
	return vec3(0.00023, 0.00049, 0.00185) + mist * (0.15 + 3.5 * haze * haze * haze) * falloff + traces(p);
}

// The nucleus rotates as a unit. Its four central spheres form a tetrahedron.
vec3 center(int i) {
	float u = (i & 1) == 0 ? -1.0 : 1.0;
	float v = (i & 2) == 0 ? -1.0 : 1.0;
	vec3 p = vec3(0, 0.13 * u, 0.26 * v);
	switch (i / 4) {
		case 1: p = p.xzy; break;
		case 2: p = p.yxz; break;
		case 3: p = p.zxy; break;
		case 4: p = p.yzx; break;
		case 5: p = p.zyx; break;
		case 6: p = 0.068 * vec3(u, v, u * v); break;
	}
	p.yz = rotate(0.33) * p.yz;
	return p;
}

vec3 pigment(int i) {
	return ((i ^ (i >> 1) ^ (i >> 2)) & 1) == 1 ? vec3(1, 0.096, 0.005) : vec3(0.002, 0.37, 0.76);
}

vec3 shade(int id, vec3 point, vec3 normal, mat3 view) {
	vec3 dye = pigment(id);
	vec3 reflected = reflect(vec3(0, 0, -1), normal);
	vec3 key = normalize(vec3(-0.33, 0.58, 0.38) - point);
	vec3 back = normalize(vec3(0.47, 0.24, 0.02) - point);
	float visibility = 1.0;
	vec3 bounce = vec3(0);
	for (int i = 0; i < 28; i++) {
		if (i == id) continue;
		vec3 d = view * center(i) - point;
		float inv = inversesqrt(dot(d, d));
		float facing = saturate(dot(normal, d) * inv);
		float angle = radius * radius * inv * inv;
		visibility *= 1.0 - facing * angle;
		float r = saturate(dot(reflected, d) * inv);
		bounce += pigment(i) * (r * facing * exp(-20.0 * abs(1.0 - r * r - angle)));
	}

	vec3 p = 3.0 * (transpose(view) * normal) + vec3(id, 0, 0);
	float turbulence = 0.0;
	for (int i = 0; i < 4; i++) {
		vec3 n = vec3(noise2D(p.xy), noise2D(p.yz), noise2D(p.zx)) - 0.5;
		turbulence += (n.x + n.y + n.z) / float(i + 1);
		p = p * 2.3 + 2.0 * n.yzx;
	}
	float vein = exp(-19.0 * abs(turbulence - 0.22));
	float edge = saturate(1.0 - normal.z);
	float diffuse = saturate(dot(normal, key));
	float light = saturate(dot(reflected, key));
	float core = saturate(0.62 - 3.3 * dot(point, normal));
	float corona = pow(saturate(dot(normal, back)), 5.0);
	float heat = 0.029 + 0.55 * diffuse * diffuse + 2.4 * edge * edge + 2.0 * core;
	float glow = 0.20 + 0.91 * abs(turbulence) + 1.1 * vein;
	vec3 rgb = dye * (heat * glow + 0.012);
	rgb += vec3(0.16, 0.71, 1) * (1.7 * corona + 0.17 * pow(light, 5.0));
	rgb += vec3(1, 0.96, 0.80) * (7.5 * pow(light, 145.0) + 0.65 * pow(light, 32.0));
	rgb += bounce * (0.18 + 1.2 * edge);
	float energy = 6.4 * pow(edge, 3.8) + 2.3 * pow(core, 4.0);
	return rgb * visibility + dye * (0.001 + energy * (0.24 + 0.75 * glow));
}

void main() {
	vec2 p = (uv - 0.5) * vec2(4, 2);
	gl_FragDepth = 1.0;
	if (dot(p, p) < 0.16) {
		mat2 a = rotate(phase + 0.55), b = rotate(0.37 + 0.17 * sin(phase));
		mat3 view = mat3(vec3(a[0].x, b[1] * a[0].y), vec3(0, b[0]), vec3(a[1].x, b[1] * a[1].y));
		int id = -1;
		float z = -4.0;
		for (int i = 0; i < 28; i++) {
			vec3 c = view * center(i);
			float d = radius * radius - dot(p - c.xy, p - c.xy);
			if (d > 0.0 && c.z + sqrt(d) > z) {
				z = c.z + sqrt(d);
				id = i;
			}
		}
		if (id >= 0) {
			vec3 point = vec3(p, z);
			color = vec4(shade(id, point, (point - view * center(id)) / radius, view), 1);
			gl_FragDepth = 0.5 - z / 8.0;
			return;
		}
	}
	color = vec4(atmosphere(p), 1);
}
`;

	const dustCount = 12288;
	const particles = shared + `
const float tau = 6.28318530718;
const int dustCount = ${dustCount};
uniform float scale;
uniform int stride;
uniform int samplesPerTrack;
flat out vec3 light;
flat out float falloff;

// Integrate a Gaussian over the same area when drawing at a smaller resolution.
void splat(vec3 p, vec3 rgb, float sigma) {
	float variance = sigma * sigma * scale * scale;
	float filtered = variance + (1.0 - scale * scale) / 12.0;
	light = rgb * (variance / filtered);
	gl_Position = vec4(p.x * 0.5, p.y, -p.z * 0.25, 1);
	gl_PointSize = ceil(8.0 * sqrt(filtered));
	falloff = -0.5 * gl_PointSize * gl_PointSize / filtered;
}

void dust(uint seed) {
	float r = random01(seed), phi = tau * random01(seed + 1u);
	float z = 2.0 * random01(seed + 2u) - 1.0;
	float rho = sqrt(1.0 - z * z);
	vec3 p = vec3(rho * cos(phi), rho * sin(phi), z) * (0.31 + 2.55 * r * r);
	p.xz = rotate(r < 0.32 ? phase : 0.11 * sin(phase + phi)) * p.xz;
	vec3 hue = random01(seed + 3u) < 0.42 ? vec3(1, 0.34, 0.08) : vec3(0.10, 0.64, 1);
	float energy = 0.00035 + 0.32 * pow(random01(seed + 4u), 12.0);
	float sigma = 0.35 + 0.4 * random01(seed + 5u) + 0.89 * p.z * p.z;
	splat(p, hue * energy * (p.z > 0.2 ? 0.17 : 1.0) / (sigma * sigma), sigma);
}

struct Orbit {
	float electrons, radius, eccentricity, inclination, angle, turns, start, size;
	vec3 color;
};
const Orbit orbits[3] = Orbit[3](
	Orbit(2., 1.64 * 0.480750, 0.065, -0.96, 0.805,  3., 0.80, 0.91, vec3(1, 0.30, 0.037)),
	Orbit(8., 1.64 * 0.629961, 0.073, -1.05, 2.402, -2., 4.17, 0.64, vec3(0.080, 0.36, 1)),
	Orbit(4., 1.64,            0.032,  1.33, 0.130,  1., 2.85, 1.05, vec3(0.012, 1, 0.680))
);

vec3 position(Orbit orbit, float mean) {
	float e = orbit.eccentricity, E = mean;
	for (int i = 0; i < 3; i++)
		E -= (E - e * sin(E) - mean) / (1.0 - e * cos(E));
	vec3 p = orbit.radius * vec3(cos(E) - e, sqrt(1.0 - e * e) * sin(E), 0);
	p.yz = rotate(orbit.inclination) * p.yz;
	p.xy = rotate(orbit.angle) * p.xy;
	p.xz = rotate(0.085 * sin(phase)) * p.xz;
	p.yz = rotate(0.072 * cos(phase)) * p.yz;
	p.xy = rotate(0.05 * sin(phase)) * p.xy;
	return p;
}

void main() {
	if (gl_VertexID < dustCount) {
		dust(6u * uint(gl_VertexID));
		return;
	}

	// Each electron has a central strand, four filaments, eleven scatter
	// strands and two extra points for the soft halo around its head.
	int electron = (gl_VertexID - dustCount) / (samplesPerTrack + 2);
	int i = (gl_VertexID - dustCount) % (samplesPerTrack + 2);
	Orbit orbit = orbits[electron < 2 ? 0 : electron < 10 ? 1 : 2];
	float spacing = tau / orbit.electrons;
	float head = orbit.start + float(electron) * spacing + orbit.turns * phase;
	if (i < 7 || i >= samplesPerTrack) {
		float offset = i < 7 ? float(i - 3) * 0.0012 * orbit.turns : 0.0;
		float energy = i < 7 ? 18.0 : i == samplesPerTrack ? 1.3 : 0.16;
		float sigma = i < 7 ? 3.1 : i == samplesPerTrack ? 9.0 : 22.0;
		splat(position(orbit, head + offset), orbit.color * energy, sigma * orbit.size);
		return;
	}

	// Preserve the CUDA sample indices, including their random seeds.
	if (i >= 2048) i = 2048 + (i - 2048) * stride;
	int strand = i / 2048;
	float t = float(i % 2048) / 2048.0;
	vec3 p = position(orbit, head - sign(orbit.turns) * 1.35 * spacing * t);
	float fade = (1.0 - t) * (1.0 - t) * (1.3 + 2.9 * exp(-28.0 * t));
	float energy = 0.85, sigma = 0.50;
	if (strand > 0 && strand < 5) {
		float wave = 11.0 * t + float(strand) * 1.59 + float(electron);
		p.xz = rotate(orbit.size * 0.04 * sin(wave) * t) * p.xz;
		p.yz = rotate(orbit.size * 0.058 * cos(wave) * t) * p.yz;
		energy = 0.20;
	} else if (strand >= 5) {
		uint seed = 4u * uint(electron * 32768 + i);
		float r = random01(seed);
		float spread = (0.009 + 0.17 * orbit.size * sqrt(t)) * r * r;
		float phi = tau * random01(seed + 1u);
		p.xy += spread * vec2(cos(phi), sin(phi));
		energy = 0.011 + 1.86 * pow(random01(seed + 2u), 46.0);
		sigma = 0.45 + 0.55 * random01(seed + 3u);
	}
	float focus = 0.875 + 0.235 * p.z;
	energy *= orbit.radius * spacing * 0.41 * (strand == 0 ? 1.0 : float(stride));
	splat(p, orbit.color * energy * fade * focus * focus, sigma / focus);
}
`;

	const gaussian = `
flat in vec3 light;
flat in float falloff;
out vec4 color;
void main() {
	vec2 d = gl_PointCoord - 0.5;
	color = vec4(light * max(0.0, exp(falloff * dot(d, d)) - 0.00034), 0);
}
`;

	const bloom = `
uniform highp sampler2D scene;
in vec2 uv;
out vec4 color;
void main() {
	vec3 glow = vec3(0);
	for (int j = -3; j <= 3; j++)
		for (int i = -3; i <= 3; i++) {
			vec2 d = vec2(i, j);
			vec2 offset = 4.2 * d / vec2(1536, 768);
			glow += textureLod(scene, uv + offset, 2.0).rgb * (0.035 * exp(-0.27 * dot(d, d)));
		}
	color = vec4(glow, 1);
}
`;

	const develop = `
uniform highp sampler2D scene, glow;
in vec2 uv;
out vec4 color;
void main() {
	vec3 rgb = textureLod(scene, uv, 0.0).rgb + texture(glow, uv).rgb;
	color = vec4(sqrt(rgb / (rgb + 0.72)), 1);
}
`;

	function program(vertex, fragment) {
		const result = gl.createProgram();
		for (const [type, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
			const shader = gl.createShader(type);
			gl.shaderSource(shader, "#version 300 es\nprecision highp float;\nprecision highp int;\n" + source);
			gl.compileShader(shader);
			gl.attachShader(result, shader);
			gl.deleteShader(shader);
		}
		gl.linkProgram(result);
		if (!gl.getProgramParameter(result, gl.LINK_STATUS)) {
			const logs = gl.getAttachedShaders(result).map(shader => gl.getShaderInfoLog(shader));
			throw new Error(logs.join("\n") + gl.getProgramInfoLog(result));
		}
		return result;
	}

	// The second mip level averages each 4 × 4 block of scene radiance.
	function target(unit, width, height, depth) {
		const texture = gl.createTexture();
		gl.activeTexture(unit);
		gl.bindTexture(gl.TEXTURE_2D, texture);
		gl.texStorage2D(gl.TEXTURE_2D, depth ? 3 : 1, gl.RGBA16F, width, height);
		gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, depth ? gl.LINEAR_MIPMAP_NEAREST : gl.LINEAR);
		gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
		gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

		const frame = gl.createFramebuffer();
		gl.bindFramebuffer(gl.FRAMEBUFFER, frame);
		gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);
		if (depth) {
			const buffer = gl.createRenderbuffer();
			gl.bindRenderbuffer(gl.RENDERBUFFER, buffer);
			gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT16, width, height);
			gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, buffer);
		}
		if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE)
			throw new Error("Cannot render the Silicon-28 preview in HDR.");
		return frame;
	}

	function renderer() {
		const base = program(screen, nucleus);
		const trails = program(particles, gaussian);
		const blur = program(screen, bloom);
		const display = program(screen, develop);
		const rotation = gl.getUniformLocation(base, "phase");
		const motion = gl.getUniformLocation(trails, "phase");
		// Reduce the fill rate and scatter count on narrow pages, even on high-DPI phones.
		const compact = player.clientWidth < 600;
		const width = compact ? 768 : 1536;
		const height = width / 2;
		const stride = compact ? 4 : 1;
		const samplesPerTrack = 2048 + 15 * 2048 / stride;
		canvas.width = width;
		canvas.height = height;
		const scene = target(gl.TEXTURE0, width, height, true);
		const glow = target(gl.TEXTURE1, width / 4, height / 4, false);
		gl.activeTexture(gl.TEXTURE0);
		gl.useProgram(display);
		gl.uniform1i(gl.getUniformLocation(display, "glow"), 1);
		gl.useProgram(trails);
		gl.uniform1f(gl.getUniformLocation(trails, "scale"), height / 768);
		gl.uniform1i(gl.getUniformLocation(trails, "stride"), stride);
		gl.uniform1i(gl.getUniformLocation(trails, "samplesPerTrack"), samplesPerTrack);
		gl.blendFunc(gl.ONE, gl.ONE);

		return phase => {
			gl.bindFramebuffer(gl.FRAMEBUFFER, scene);
			gl.viewport(0, 0, width, height);
			gl.enable(gl.DEPTH_TEST);
			gl.depthMask(true);
			gl.depthFunc(gl.ALWAYS);
			gl.useProgram(base);
			gl.uniform1f(rotation, phase);
			gl.drawArrays(gl.TRIANGLES, 0, 3);

			// Hide particles behind the nucleus, but add light where trails overlap.
			gl.depthMask(false);
			gl.depthFunc(gl.LESS);
			gl.enable(gl.BLEND);
			gl.useProgram(trails);
			gl.uniform1f(motion, phase);
			gl.drawArrays(gl.POINTS, 0, dustCount + 14 * (samplesPerTrack + 2));
			gl.disable(gl.BLEND);
			gl.disable(gl.DEPTH_TEST);

			gl.bindFramebuffer(gl.FRAMEBUFFER, glow);
			gl.generateMipmap(gl.TEXTURE_2D);
			gl.viewport(0, 0, width / 4, height / 4);
			gl.useProgram(blur);
			gl.drawArrays(gl.TRIANGLES, 0, 3);
			gl.bindFramebuffer(gl.FRAMEBUFFER, null);
			gl.viewport(0, 0, width, height);
			gl.useProgram(display);
			gl.drawArrays(gl.TRIANGLES, 0, 3);
		};
	}

	const button = document.createElement("button");
	button.type = "button";
	button.innerHTML = `<svg viewBox="0 0 24 24" width="20" height="20" fill="currentColor" aria-hidden="true">
		<path class="play" d="M6 3 21 12 6 21Z"/>
		<path class="pause" d="M5 4h5v16H5zM14 4h5v16h-5z"/>
	</svg>`;
	canvas.setAttribute("aria-hidden", "true");
	player.append(button);

	const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
	let play = !reducedMotion.matches;
	let visible = false;
	let draw, request, start;
	let elapsed = 0;
	let frame = -1;

	function animate(now) {
		start ??= now - elapsed;
		elapsed = now - start;
		const next = Math.floor(elapsed * 30 / 1000);
		if (frame !== next) {
			frame = next;
			draw(1 + 2 * Math.PI * (frame % 360) / 360);
			if (!canvas.isConnected) player.insertBefore(canvas, button);
		}
		request = requestAnimationFrame(animate);
	}

	function updatePlayback() {
		cancelAnimationFrame(request);
		start = undefined;
		button.title = play ? "Pause animation" : "Play animation";
		button.setAttribute("aria-label", button.title);
		button.classList.toggle("playing", play);
		if (!play || !visible || document.hidden || button.hidden) return;
		if (!draw) {
			try {
				draw = renderer();
			} catch (error) {
				console.warn(error);
				button.hidden = true;
				return;
			}
		}
		request = requestAnimationFrame(animate);
	}

	button.addEventListener("click", () => {
		play = !play;
		updatePlayback();
	});
	reducedMotion.addEventListener("change", () => {
		play = !reducedMotion.matches;
		updatePlayback();
	});
	canvas.addEventListener("webglcontextlost", event => {
		event.preventDefault();
		cancelAnimationFrame(request);
		canvas.remove();
		button.hidden = true;
		draw = undefined;
		frame = -1;
	});
	canvas.addEventListener("webglcontextrestored", () => {
		button.hidden = false;
		updatePlayback();
	});
	document.addEventListener("visibilitychange", updatePlayback);
	new IntersectionObserver(([entry]) => {
		visible = entry.isIntersecting;
		updatePlayback();
	}).observe(player);
	updatePlayback();
})();
