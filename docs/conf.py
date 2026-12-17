"""Build the Nucleus guides and their downloadable CMake project."""

import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

root = Path(__file__).resolve().parent.parent
project = "Nucleus"
author = "Wenchao Huang"
copyright = "2025–2026, Wenchao Huang"
cmake = (root / "CMakeLists.txt").read_text(encoding="utf-8")
version = release = re.search(r"project\(Nucleus VERSION ([\d.]+)", cmake)[1]
repository = "https://github.com/WenchaoHuang/nucleus"

extensions = [
	"sphinx.ext.extlinks",
	"sphinx.ext.githubpages",
	"sphinx_copybutton",
	"sphinx_design",
]
extlinks = {
	"header": (f"{repository}/blob/main/include/nucleus/%s", "%s"),
	"example": (f"{repository}/tree/main/examples/%s", "%s"),
	"source": (f"{repository}/blob/main/%s", "%s"),
}
templates_path = ["_templates"]
exclude_patterns = ["_build"]
highlight_language = "cuda"
toc_object_entries = False
copybutton_copy_empty_lines = True

html_theme = "pydata_sphinx_theme"
html_title = f"Nucleus {version}"
html_logo = html_favicon = "favicon.svg"
html_static_path = ["_static"]
html_css_files = ["nucleus.css"]
html_js_files = [("nucleus.js", {"defer": "defer"})]
html_sidebars = {"**": ["sidebar-collapse.html", "contents.html"]}
html_theme_options = {
	"logo": {"text": project},
	"github_url": repository,
	"navbar_start": ["navbar-logo", "release"],
	"navbar_center": ["navigation"],
	"primary_sidebar_end": [],
	"secondary_sidebar_items": ["page-toc", "edit-this-page"],
	"footer_start": ["copyright"],
	"footer_end": ["theme-version"],
	"show_toc_level": 2,
	"use_edit_page_button": True,
	"search_bar_text": "Search Nucleus documentation",
	"search_as_you_type": True,
	"shorten_urls": False,
}
html_context = {
	"default_mode": "auto",
	"github_user": "WenchaoHuang",
	"github_repo": "nucleus",
	"github_version": "main",
	"doc_path": "docs",
}


def package_tutorials(app, exception):
	"""Ship the sources shown in the lessons without building CUDA on Pages."""
	if exception is None and app.builder.name == "html":
		code = root / "docs/tutorials/code"
		with ZipFile(Path(app.outdir) / "nucleus-tutorials.zip", "w", ZIP_DEFLATED) as archive:
			for path in [code / "CMakeLists.txt", *sorted(code.glob("*.cu")), root / "LICENSE"]:
				archive.write(path, path.name)


def add_silicon_preview(app, pagename, templatename, context, doctree):
	if pagename in ("index", "guide/examples"):
		app.add_js_file("silicon.js", defer="defer")


def setup(app):
	app.connect("html-page-context", add_silicon_preview)
	app.connect("build-finished", package_tutorials)
