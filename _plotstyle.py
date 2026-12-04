"""
_plotstyle.py

Shared plotting conventions for every figure produced by this pipeline, so
in-figure text prints at a size that matches the body text of the
accompanying article, regardless of how large or small a given
figure happens to be on the printed page.

Document geometry of the article (LaTeX):
    \\documentclass[a4paper,11pt]{article}
    \\usepackage[margin=1in]{geometry}
so \\textwidth = 210mm - 2*1in = 6.2677in, and body text is 11pt; table
and figure captions use \\footnotesize (~10pt at this base size), which is
the target this module matches in-figure text to.

LaTeX rescales the whole raster image uniformly by its \\includegraphics
width fraction, so the same nominal matplotlib font size ends up looking
different on the page depending on (a) how wide the figure is included
at and (b) the figure's own physical size in inches. To make in-figure
text print at a fixed *apparent* size on the page regardless of either,
the required matplotlib font size is

    S = target_pt * fig_width_in / (include_width_frac * TEXTWIDTH_IN)

i.e. inversely proportional to however much LaTeX will shrink (or, for a
figure included wider than its own native size, enlarge) the raster.
"""

TEXTWIDTH_IN = 6.2677  # \textwidth: 11pt a4paper, 1in margins (see above)
APPARENT_LABEL_PT = 10.0  # axis labels, legends, in-panel text -- matches \footnotesize
APPARENT_TICK_PT = 9.0    # tick labels, slightly smaller than axis labels


def scale(fig_width_in, include_width_frac):
    """Ratio between matplotlib font-size units and apparent on-page pt,
    for a figure fig_width_in inches wide, included in the article at
    include_width_frac of \\textwidth (e.g. 0.5 for width=0.5\\textwidth;
    for a figure placed inside a subfigure, this should be the
    subfigure's own share of \\textwidth, not just its \\includegraphics
    argument -- e.g. 0.48 for two side-by-side subfigure{0.48\\textwidth}
    panels, even though each individually says width=\\textwidth)."""
    return fig_width_in / (include_width_frac * TEXTWIDTH_IN)


def font_sizes(fig_width_in, include_width_frac):
    """(label_fs, tick_fs) in matplotlib font-size units that render at
    APPARENT_LABEL_PT / APPARENT_TICK_PT on the printed page."""
    s = scale(fig_width_in, include_width_frac)
    return APPARENT_LABEL_PT * s, APPARENT_TICK_PT * s


def rc(fig_width_in, include_width_frac):
    """plt.rc_context(...) dict that makes this figure's text -- axis
    labels, tick labels, legend, title-sized in-panel text -- print at a
    consistent apparent size on the printed page."""
    label_fs, tick_fs = font_sizes(fig_width_in, include_width_frac)
    return {
        "font.size": label_fs,
        "axes.labelsize": label_fs,
        "axes.titlesize": label_fs,
        "legend.fontsize": label_fs,
        "xtick.labelsize": tick_fs,
        "ytick.labelsize": tick_fs,
    }


# ---- mathtext stat-annotation formatters -----------------------------
# In place of plain "rho=...", "p=...", "n=..." text, so Greek letters and
# statistical symbols render in proper math/slanted style rather than as
# upright text.

def rho_str(v):
    return rf"$\rho={v:.2f}$"


def r_str(v):
    return rf"$r={v:.2f}$"


def eta2_str(v):
    return rf"$\eta^2={v:.2f}$"


def p_str(v):
    if v < 0.001:
        return rf"$p={v:.1e}$"
    if v < 0.01:
        return rf"$p={v:.3f}$"
    return rf"$p={v:.2f}$"


def n_str(v):
    return rf"$n={int(v)}$"
