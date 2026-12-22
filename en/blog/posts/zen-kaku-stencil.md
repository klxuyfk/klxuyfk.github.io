---
date: 2026-12-22
slug: zen-kaku-stencil
image: blog/posts/images/zks-specimen.png
description: >-
  Zen Kaku Stencil is a free (SIL OFL 1.1) Japanese stencil font with 6,682 kanji whose outlines
  are cleaned for CAD: all 7,734 typeable characters extrude in SolidWorks 2026.
categories:
  - Zen Kaku Stencil
translation: /ja/blog/zen-kaku-stencil/
about_software:
  - name: Zen Kaku Stencil
    repo: https://github.com/klxuyfk/zen-kaku-stencil
    license: https://spdx.org/licenses/OFL-1.1
    softwareVersion: "1.100"
faq:
  - q: Can I use Zen Kaku Stencil in CAD?
    a: Yes. All 7,734 typeable characters were inserted as sketch text, dissolved, profile-checked and extruded in SolidWorks 2026, and all of them passed. Other CAD programs have not been tested.
  - q: Which CAD programs has it been tested in?
    a: SolidWorks 2026, plus a scripted check with the OpenCASCADE 8.0 kernel. Fusion, Onshape, FreeCAD and others have not been tested.
  - q: Why do ordinary fonts fail when I extrude text in CAD?
    a: A font only has to render on screen. Self-intersecting or touching outlines, needle-thin vertices and tiny slivers render fine but turn into invalid or open profiles in CAD. Zen Kaku Stencil checks and removes them for every glyph.
  - q: Can I make a stencil plate on a 3D printer?
    a: Yes. The author makes stencil plates with this font on a 3D printer. Use an extruded cut on a plate, and choose a cap height at which the narrowest bridge stays above what your printer can resolve.
  - q: Can I use it for laser cutting, waterjet or CNC routing?
    a: Yes. Pick the cap height from the bridge widths in this post so that the narrowest bridge is larger than the smallest feature of your process. The estimates have not been tested by cutting.
  - q: Can I use it for raised lettering as well as for stencil plates?
    a: Yes. The same profiles work for an extrude (raised lettering) and for an extruded cut (a stencil plate).
  - q: Why should I not use the bold checkbox in SolidWorks?
    a: It synthesises a bold whose outlines self-intersect, and those profiles cannot be extruded. Zen Kaku Stencil 1.100 has a Regular weight only.
  - q: How many characters does it cover?
    a: 7,792 glyphs, of which 6,682 are kanji, plus hiragana, katakana, Latin letters and symbols. 7,734 characters can be typed in SolidWorks.
  - q: Can I use Zen Kaku Stencil in commercial work?
    a: Yes. The SIL Open Font License 1.1 allows commercial use, embedding and modification. What it does not allow is selling the font files on their own.
  - q: How wide are the bridges?
    a: 60 units on the 1000-unit em, which is 1.7 mm at a 20 mm cap height. In dense kanji they narrow to as little as half of that.
  - q: Can I make the bridges wider?
    a: Yes, by regenerating the font with the scripts in the repository. The bridge width is the STENCIL_W setting, 60 units by default.
---

# Zen Kaku Stencil: a Japanese stencil font that works in CAD

[Zen Kaku Stencil](https://github.com/klxuyfk/zen-kaku-stencil) is a free Japanese stencil font
(SIL Open Font License 1.1) with 7,792 glyphs, 6,682 of them kanji. Its main point is that it is
ready for CAD and other design software. The outlines were checked and cleaned glyph by glyph so
that each character dissolves into a valid closed profile. In SolidWorks 2026, all 7,734 characters
that can be typed were inserted as sketch text, dissolved, profile-checked and extruded, and all of
them passed. The same profiles work for raised lettering and for stencil plates, and the author
uses the font to make stencil plates on a 3D printer.

![Sample lines set in Zen Kaku Stencil: 危険 高電圧, 立入禁止 第三工場 治具, kana, 日目田品門, Latin letters A to M and a to m, and digits. Every enclosed shape has a small gap.](images/zks-specimen.png)

<!-- more -->

*Version 1.100, released on 2026-11-21. Figures checked on 2026-11-30.*

## Why does a font need to be cleaned for CAD?

Because rendering on screen and extruding in CAD are different tests. A text font only has to
look right. CAD turns each outline into a sketch profile, and small defects that are invisible on
screen break that step:

- outlines that cross themselves or touch another outline,
- needle-thin vertices and hairline gaps between strokes,
- slivers and steps a few units wide beside a cut.

After the CAD spline fit these become self-intersecting or open profiles, or edges too small to
machine. Zen Kaku Stencil checks every glyph for floating islands, self-intersections, touching
contours, micro segments and needle vertices (`scripts/lint.py` in the repository), and counts the
short edges and sharp tips that the cuts create (`scripts/audit_font.py`). New edges shorter than
12 units (0.34 mm at a 20 mm cap height) are removed in a finishing pass; one remains in the whole
font, an 8-unit step in 嗣.

## How was it checked in CAD?

**SolidWorks 2026.** A script inserted the 7,734 typeable characters as sketch text in batches,
dissolved them, checked the profiles and extruded them. All 7,734 passed.

**OpenCASCADE 8.0.** As a second check, the same characters were turned into faces at a 20 mm cap
height and extruded by 3 mm with the kernel that FreeCAD is built on, through its Python
bindings. The shape checker found 0 floating islands, 0 invalid faces and 0 invalid solids. The
same check on the parent font, Zen Kaku Gothic New, flagged invalid faces in 119 characters; in 113
of them a contour touches itself or another contour at a single point, which a text renderer
ignores and a CAD kernel rejects.

Other CAD programs have not been tested. If a character fails in yours, please report it in the
[issue tracker](https://github.com/klxuyfk/zen-kaku-stencil/issues).

## How do I use it in CAD?

Install the TTF, pick the font for sketch text, then dissolve the text and extrude it.

1. Download and install `ZenKakuStencil-Regular.ttf`.
2. Choose "Zen Kaku Stencil" as the sketch-text font. Leave the bold checkbox off: it synthesises a
   bold whose outlines self-intersect, and those cannot be extruded. The italic checkbox only
   slants the outlines and should work, but it has not been tested on the whole font.
3. Dissolve the text, then extrude it for raised lettering or use an extruded cut for a stencil
   plate. The same profiles work for both.

## Can I print a stencil plate on a 3D printer?

Yes. The author makes stencil plates with this font on a 3D printer. In CAD, a stencil plate is an
extruded cut of the dissolved text through a plate. What decides whether a plate works is the
narrowest bridge, so choose the cap height from the table below and keep the bridges above what
your printer can resolve.

## What is in the font?

| Item | Value |
| --- | --- |
| Version | 1.100, released 2026-11-21 |
| Weight | Regular only |
| Glyphs | 7,792 (6,682 kanji, plus kana, Latin and symbols) |
| Characters you can type in SolidWorks | 7,734 |
| Glyphs with bridges / bridges in total | 5,436 / 17,103 |
| Floating islands | 0 |
| Licence | SIL Open Font License 1.1 |
| Parent typeface | Zen Kaku Gothic New Regular (OFL) |
| CAD check | SolidWorks 2026: 7,734 of 7,734 characters extrude |
| Second CAD-kernel check | OpenCASCADE 8.0: 7,734 characters, 0 islands, 0 invalid shapes |
| Download | [TTF](https://github.com/klxuyfk/zen-kaku-stencil/raw/main/fonts/ttf/ZenKakuStencil-Regular.ttf), or the [zip with the licence text](https://github.com/klxuyfk/zen-kaku-stencil/releases/latest) |

## How small can I cut it?

The bridge width scales with the cap height. The font uses 1000 units per em and a cap height of
700 units. The standard bridge is 60 units, and in dense characters it can narrow to half of that.

| Cap height | Stroke | Bridge | Smallest bridge in dense kanji |
| --- | --- | --- | --- |
| 10 mm | 1.0 mm | 0.9 mm | about 0.4 mm |
| 20 mm | 1.9 mm | 1.7 mm | about 0.9 mm |
| 50 mm | 4.8 mm | 4.3 mm | about 2.1 mm |

![日 and 響 at the same size, with the cut regions in red. The gaps in 響 are visibly narrower than those in 日.](images/zks-dense-en.png)

For a rough guide by process, the next table takes the narrowest bridge of each of the 6,682
kanji (the stroke width for kanji without a bridge) and gives the cap height at which it reaches a
given minimum feature size.

| Process (assumed minimum feature) | Cap height for 95 % of the kanji | Cap height for all of them |
| --- | --- | --- |
| Fine laser or photo-etching (0.1 mm) | 1.8 mm | 2.3 mm |
| CO2 laser on acrylic (0.3 mm) | 5.4 mm | 7.0 mm |
| Waterjet (1.0 mm) | 18.0 mm | 23.3 mm |
| Router with a 1/8 in (3.175 mm) bit | 57.0 mm | 74.1 mm |

This is a rough estimate with known gaps. The minimum feature sizes are typical values, not
measurements of any machine. The table assumes that no stroke is thinner than its bridge; the
thinnest ink was not measured. The plates were not cut for this table. Before a production run,
cut the densest characters you need on your own machine and material.

## How are the bridges placed?

A stencil keeps each enclosed counter attached with thin bridges, so that the inside of 口 does
not fall out of the plate. Zen Kaku Stencil places the bridges with stroke data from KanjiVG:
where one stroke ends against another, the ending stroke stops one bridge width short of the
joint, and the stroke it meets is left whole. The right vertical of 口 stops above the bottom bar.
In 日, the middle bar stops before it reaches the right vertical. The idea is that a gap sits where
a brush would stop in regular script (kaisho). Whether this reads better than other placements has
not been tested with readers.

![Top row: 口 日 目 田 門 B あ in Zen Kaku Gothic New. Bottom row: the same characters in Zen Kaku Stencil, with the ink removed by each cut shown in red. The cuts are small rectangles at the ends of strokes.](images/zks-parent-vs-stencil-en.png)

The bridges of a character are chosen as a minimum spanning tree over its counters, so a character
gets one bridge per counter. Cuts through diagonal sweeps such as ノ and ㇏ are avoided where
possible. Counters too small to open are filled. Characters without stroke data (such as symbols,
compatibility ideographs and the 323 kanji that KanjiVG does not cover) are cut by the shape of the
outline alone. The whole font is regenerated from the parent font and KanjiVG by the scripts in
the repository; no glyph was edited by hand.

![口, 日 and 目 enlarged. Blue arrows show the direction of the stroke that ends at each gap. In 口 the right vertical stops above the bottom bar; in 日 and 目 the inner bars stop short of the right vertical, and the right vertical stops above the bottom bar.](images/zks-stroke-stop-en.png)

## What are the limits?

- Regular only. The Bold of version 1.000 is in the
  [v1.000 release](https://github.com/klxuyfk/zen-kaku-stencil/releases/tag/v1.000), with the older
  cut geometry.
- Dense characters have small counters and narrow bridges. Cut them larger.
- 23 counters too small to bridge, in 18 characters, are filled instead of opened, so those spots
  are darker than in the parent font: 堯 愛 編 翼 艢 蝙 贄 醤 鴆 鬮 鬯 騙 驚 蘒 鼇 ☝ ☞ ☟.
- Besides the 8-unit step in 嗣, nine corners of 40 to 45 degrees remain at the ends of slots that
  run along the side of a stroke.
- Only SolidWorks 2026 and the OpenCASCADE kernel have been tried.

## FAQ

### Can I use Zen Kaku Stencil in CAD?

Yes. All 7,734 typeable characters were inserted as sketch text, dissolved, profile-checked and extruded in SolidWorks 2026, and all of them passed. Other CAD programs have not been tested.

### Which CAD programs has it been tested in?

SolidWorks 2026, plus a scripted check with the OpenCASCADE 8.0 kernel. Fusion, Onshape, FreeCAD and others have not been tested.

### Why do ordinary fonts fail when I extrude text in CAD?

A font only has to render on screen. Self-intersecting or touching outlines, needle-thin vertices and tiny slivers render fine but turn into invalid or open profiles in CAD. Zen Kaku Stencil checks and removes them for every glyph.

### Can I make a stencil plate on a 3D printer?

Yes. The author makes stencil plates with this font on a 3D printer. Use an extruded cut on a plate, and choose a cap height at which the narrowest bridge stays above what your printer can resolve.

### Can I use it for laser cutting, waterjet or CNC routing?

Yes. Pick the cap height from the bridge widths in this post so that the narrowest bridge is larger than the smallest feature of your process. The estimates have not been tested by cutting.

### Can I use it for raised lettering as well as for stencil plates?

Yes. The same profiles work for an extrude (raised lettering) and for an extruded cut (a stencil plate).

### Why should I not use the bold checkbox in SolidWorks?

It synthesises a bold whose outlines self-intersect, and those profiles cannot be extruded. Zen Kaku Stencil 1.100 has a Regular weight only.

### How many characters does it cover?

7,792 glyphs, of which 6,682 are kanji, plus hiragana, katakana, Latin letters and symbols. 7,734 characters can be typed in SolidWorks.

### Can I use Zen Kaku Stencil in commercial work?

Yes. The SIL Open Font License 1.1 allows commercial use, embedding and modification. What it does not allow is selling the font files on their own.

### How wide are the bridges?

60 units on the 1000-unit em, which is 1.7 mm at a 20 mm cap height. In dense kanji they narrow to as little as half of that.

### Can I make the bridges wider?

Yes, by regenerating the font with the scripts in the repository. The bridge width is the STENCIL_W setting, 60 units by default.

## Links and credits

- Font, scripts and documentation:
  [github.com/klxuyfk/zen-kaku-stencil](https://github.com/klxuyfk/zen-kaku-stencil)
- Parent typeface: [Zen Kaku Gothic New](https://github.com/googlefonts/zen-kakugothic),
  Copyright 2022 The Zen Kaku Gothic Project Authors, designed by Yoshimichi Ohira, SIL OFL 1.1.
- Stroke data: [KanjiVG](https://kanjivg.tagaini.net/), Copyright Ulrich Apel,
  CC BY-SA 3.0. Used during generation only; not part of the font.

*Figures in this post refer to version 1.100. The images were drawn from the font files for this
post.*
