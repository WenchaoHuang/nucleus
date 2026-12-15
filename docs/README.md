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
python -m sphinx -W --keep-going -b html -d build/doctrees docs build/html
python -m http.server 8000 --bind 127.0.0.1 --directory build/html
```

Open [the local site](http://127.0.0.1:8000/). Rebuild after editing a page and reload the browser. Add `-E -a` to the Sphinx command to rebuild every page and refresh the cached environment.

## Maintain the tutorials

Edit [the CUDA sources](tutorials/code) first. The pages use `literalinclude` for code listings. The HTML build packages those same sources, their CMake file and the license as `build/html/nucleus-tutorials.zip`. The archive contains an application project that links against an installed Nucleus package.

Follow [the installation guide](guide/installation.rst) to install Nucleus and configure `build/tutorials`. On a CUDA machine, run all eight programs from the repository root.

```sh
cmake --build build/tutorials --config Release --parallel
ctest --test-dir build/tutorials -C Release --output-on-failure
```

The `julia` test writes `build/tutorials/julia.ppm`. To update the cover after changing the renderer, encode the new output with FFmpeg.

```sh
ffmpeg -i build/tutorials/julia.ppm -c:v libwebp -quality 93 -compression_level 6 docs/images/julia.webp
```

## Publishing

[The Pages workflow](../.github/workflows/deploy-pages.yml) checks the Sphinx build on pull requests affecting the documentation. A matching push to `main` or a manual workflow dispatch builds and deploys the HTML artifact. Keep generated pages, the virtual environment and CMake output under the ignored `build/` directory.
