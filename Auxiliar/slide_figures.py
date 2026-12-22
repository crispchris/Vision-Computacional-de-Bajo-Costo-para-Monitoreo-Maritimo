"""Slide version of the thesis figures: a PNG in Roboto Light, #17365d.

Every figure script (eda_dataset, eval_analysis, groups_comparison,
preprocessing_diagram, pipeline_diagram, compression_results,
qualitative_examples) keeps its report outputs (Times New Roman, PDF/SVG/PNG)
and, through save_slide_png, also writes one PNG for the slides, next to
them in the same <en|es> folder: <name>_slides.png.

  * every text in Roboto Light (bold text in Roboto Bold, italics kept), and
    the mathtext of it() too; the typewriter of tt() and of the file names
    (cmtt10, monospace) stays as it is;
  * the body text at 16 pt and every other text in proportion (a 9 pt label
    next to a 10 pt body becomes 14.4 pt): the figure is rendered `scale` =
    16 / base_size times larger and the PNG declares SLIDE_DPI, so placed
    at its native size on a slide the body reads 16 pt and the layout is
    the report's, lines and markers included;
  * every black text in #17365d; coloured or white text (labels on a
    coloured box) keeps its colour;
  * no figure background, as the slide PNG of the diagrams already had.

The figure is restyled in place and restored afterwards, so call it after
the report outputs are saved; the inline notebook view is unchanged.

The Roboto TTFs go in Fonts/ at the project root, which git does not track:
the first figure that needs them downloads them (googlefonts/roboto v2.138
release) and registers them with matplotlib.
"""
import io
import urllib.request
import zipfile
from pathlib import Path

import matplotlib
from matplotlib import font_manager
from matplotlib.colors import to_rgb
from matplotlib.text import Text

SLIDE_FONT = "Roboto"
SLIDE_TEXT_SIZE = 18           # pt, body text at native size
SLIDE_TEXT_COLOR = "#17365d"
SLIDE_DPI = 300                # dpi the PNG declares
SLIDE_SUFFIX = "_slides"       # <name>_slides.png, next to <name>.pdf
# The box the image fills on the slide: the area under the title of a 16:9
# Google Slides slide (10 x 5.625 in) with 0.4 in margins. Figures laid out
# for the slides (preprocessing_diagram) keep this width whatever
# SLIDE_TEXT_SIZE is, and only the text grows; past this height they
# squeeze the empty space of their drawing. Set the image to this width in
# Google Slides (Format options > Size & rotation) and the text there is
# SLIDE_TEXT_SIZE: Slides ignores the dpi of the PNG.
SLIDE_WIDTH_IN = 9.2
SLIDE_HEIGHT_IN = 4.2

FONT_DIR = Path(__file__).resolve().parents[1] / "Fonts"
FONT_URL = ("https://github.com/googlefonts/roboto/releases/download/"
            "v2.138/roboto-unhinted.zip")
FONT_FILES = ("Roboto-Light.ttf", "Roboto-LightItalic.ttf",
              "Roboto-Bold.ttf", "Roboto-BoldItalic.ttf")
# Text in these families keeps its face: the typewriter of the dataset ids
# and file names.
MONO_FAMILIES = {"cmtt10", "monospace", "courier new", "dejavu sans mono"}

# mathtext of it() (\mathit, \mathbfit) and of formulas, in the same faces.
MATHTEXT_RC = {
    "mathtext.fontset": "custom",
    "mathtext.rm": f"{SLIDE_FONT}:light",
    "mathtext.it": f"{SLIDE_FONT}:italic:light",
    "mathtext.bf": f"{SLIDE_FONT}:bold",
    "mathtext.bfit": f"{SLIDE_FONT}:italic:bold",
    "mathtext.sf": f"{SLIDE_FONT}:light",
}

_registered = False


def ensure_fonts():
    """Download the Roboto TTFs to FONT_DIR if missing; register them once."""
    global _registered
    if _registered:
        return
    missing = [f for f in FONT_FILES if not (FONT_DIR / f).is_file()]
    if missing:
        print(f"Downloading Roboto to {FONT_DIR} ...")
        with urllib.request.urlopen(FONT_URL, timeout=60) as resp:
            archive = zipfile.ZipFile(io.BytesIO(resp.read()))
        FONT_DIR.mkdir(parents=True, exist_ok=True)
        for name in missing:
            (FONT_DIR / name).write_bytes(archive.read(name))
    for name in FONT_FILES:
        font_manager.fontManager.addfont(str(FONT_DIR / name))
    _registered = True


def slide_path(lang_dir, name):
    """Path of the slide PNG of figure `name`: <lang_dir>/<name>_slides.png."""
    return Path(lang_dir) / f"{name}{SLIDE_SUFFIX}.png"


def slide_rc():
    """rc_context that draws a figure in Roboto Light from the start.

    For figures that measure their text while they are laid out
    (pipeline_diagram): restyling them afterwards would keep the Times
    measurements. Save them with save_slide_png all the same, for the
    colour and the scale.
    """
    ensure_fonts()
    return matplotlib.rc_context({"font.family": SLIDE_FONT,
                                  "font.weight": "light", **MATHTEXT_RC})


def _is_black(color):
    """True for black and near-black greys: the default text colour."""
    try:
        r, g, b = to_rgb(color)
    except ValueError:
        return False
    return max(r, g, b) <= 0.3 and max(r, g, b) - min(r, g, b) <= 0.05


def _is_bold(weight):
    """True for a weight drawn bold (semibold and heavier)."""
    if isinstance(weight, str):
        weight = font_manager.weight_dict.get(weight, 400)
    return weight >= 600


def _texts(fig):
    """Every Text of `fig` (titles, labels, ticks, legends, annotations)."""
    return fig.findobj(lambda a: isinstance(a, Text))


def save_slide_png(fig, path, base_size, dpi=SLIDE_DPI, **savefig_kw):
    """Save the slide PNG of `fig` to `path` (see slide_path); returns it.

    `base_size` is the body text size of the figure in points (the
    rcParams font.size or FS_TEXT of the script): it is what lands at
    SLIDE_TEXT_SIZE, and every other text in proportion. The whole figure
    scales with it, drawing and spacing included. A figure already laid out
    in slide sizes (build_slide_figure of preprocessing_diagram) passes
    base_size=SLIDE_TEXT_SIZE and is saved at its own size.

    Extra keywords go to savefig (bbox_inches='tight' by default).
    """
    ensure_fonts()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    savefig_kw.setdefault("bbox_inches", "tight")
    savefig_kw.setdefault("facecolor", "none")
    scale = SLIDE_TEXT_SIZE / base_size

    saved = []
    for t in _texts(fig):
        fp = t.get_fontproperties()
        saved.append((t, fp.copy(), t.get_color()))
        new = fp.copy()
        families = [f.lower() for f in fp.get_family()]
        if not any(f in MONO_FAMILIES for f in families):
            new.set_family(SLIDE_FONT)
            new.set_weight("bold" if _is_bold(fp.get_weight()) else "light")
        t.set_fontproperties(new)
        if _is_black(t.get_color()):
            t.set_color(SLIDE_TEXT_COLOR)

    try:
        with matplotlib.rc_context(MATHTEXT_RC):
            # Rendered `scale` times larger, declared at `dpi`: at native size
            # the whole figure is `scale` times the report one.
            fig.savefig(path, format="png", dpi=dpi * scale,
                        pil_kwargs={"dpi": (dpi, dpi)}, **savefig_kw)
    finally:
        for t, fp, color in saved:
            t.set_fontproperties(fp)
            t.set_color(color)
    return path
