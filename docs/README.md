# Nucleus documentation

The [published documentation](https://wenchaohuang.github.io/nucleus/) is built with Sphinx and the PyData Sphinx Theme. The entry point is [index.rst](index.rst). The documentation build needs Python 3.11 and the packages in [requirements.txt](requirements.txt). It can run without CUDA.

## Preview a checkout

Run the commands below from the Nucleus repository root. Create a virtual environment once and activate it in your current shell.

```sh
python -m venv build/docs-env
```

On Linux use `source build/docs-env/bin/activate`. In PowerShell use `.\build\docs-env\Scripts\Activate.ps1`. You can also substitute the environment's Python executable for `python` in the remaining commands.

```sh
python -m pip install -r docs/requirements.txt
python -m sphinx -W --keep-going -E -a -b html -d build/doctrees docs build/html
python -m http.server 8000 --bind 127.0.0.1 --directory build/html
```

Open [the local site](http://127.0.0.1:8000/). Rebuild after editing a page and reload the browser. The `-E -a` flags rebuild every page so the search index includes the full C++ reference.

## Maintain the tutorials

Edit [the CUDA sources](tutorials/code) first. The pages use `literalinclude` for code listings. The HTML build packages those same sources, their CMake file and the license as `build/html/nucleus-tutorials.zip`. The archive contains an application project that links against an installed Nucleus package.

Follow [the installation guide](guide/installation.rst) to install Nucleus and configure `build/tutorials`. On a CUDA machine, run all eight programs from the repository root.

```sh
cmake --build build/tutorials --config Release --parallel
ctest --test-dir build/tutorials -C Release --output-on-failure
```

The `julia` test writes `build/tutorials/julia.ppm`. To update the image in the Julia set lesson, encode the new output with FFmpeg.

```sh
ffmpeg -i build/tutorials/julia.ppm -c:v libwebp -quality 93 -compression_level 6 docs/images/julia.webp
```

## Update the home page animation

The home page and the [Silicon-28 section of Examples](guide/examples.rst#silicon-28) load [silicon.js](_static/silicon.js). WebGL 2 draws the animation in the browser. The two pages share a still image with the repository README. It remains visible when WebGL is unavailable or the reader prefers reduced motion.

When changing [the CUDA scene](../examples/silicon/scene.cuh), keep the browser shaders in sync. Compare the first frame and the pose at two seconds with CUDA frames 0 and 60. Check that pausing, scrolling off screen and returning preserve the pose.

To refresh the still, build `silicon` and render frame `0` from the repository root. Convert the resulting `silicon.ppm` to WebP with FFmpeg.

```sh
ffmpeg -y -i silicon.ppm -c:v libwebp -quality 92 docs/_static/silicon.webp
```

## Publishing

[The Pages workflow](../.github/workflows/deploy-pages.yml) checks the Sphinx build on pull requests affecting the documentation. A matching push to `main` or a manual workflow dispatch builds and deploys the HTML artifact. Keep generated pages, the virtual environment and CMake output under the ignored `build/` directory.
