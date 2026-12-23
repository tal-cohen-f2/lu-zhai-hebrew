# Lu Zhai Hebrew (לוּ זָ'אי עִבְרִית)

A Hebrew typeface inspired by Tang-era *Kaishu* brush calligraphy and *líubái* (留白) breathing space — combining classic Hebrew letterforms with rising horizontal strokes, crisp *zhé* brush shoulders, bamboo-blade tapers, and calligraphic Niqqud.

Designed by **Tal Cohen** and implemented using Google Antigravity CLI with Gemini 4 Neon.

![Lu Zhai Hebrew Specimen](specimen.png)

- **Full PDF specimen (including complete Niqqud & Dagesh tables):** [`showcase.pdf`](showcase.pdf)
- **Live web specimen (WOFF2):** [showcase.html](https://tal-cohen-f2.github.io/lu-zhai-hebrew/showcase.html)

---

## Features

- **Two style-linked weights:** Regular (`400`) and parametric calligraphic Bold (`700`)
- **Complete Hebrew glyph set (70 glyphs):**
  - All 27 Hebrew letters (including final forms *sofiyot*)
  - All 16 Niqqud marks (vowels, *hatafim*, *dagesh/mapiq/shuruq*, *shin/sin* dots, *meteg*, *rafe*) with OpenType `GDEF`/`GPOS` mark-to-base anchors
  - Digits `0–9` and 17 punctuation marks (including *maqaf*, *geresh*, *gershayim*)
  - Optical OpenType `kern` table (91 kerning pairs)
- **Formats included:** Desktop OpenType (`.otf`) and Web Font (`.woff2`)

---

## Usage

### Desktop (Linux, macOS, Windows)
Download and install [`LuZhaiHebrew-Regular.otf`](LuZhaiHebrew-Regular.otf) and [`LuZhaiHebrew-Bold.otf`](LuZhaiHebrew-Bold.otf).

### Web (`@font-face` with WOFF2)
```css
@font-face {
  font-family: "Lu Zhai Hebrew";
  src: url("LuZhaiHebrew-Regular.woff2") format("woff2");
  font-weight: 400;
  font-style: normal;
  font-display: swap;
}

@font-face {
  font-family: "Lu Zhai Hebrew";
  src: url("LuZhaiHebrew-Bold.woff2") format("woff2");
  font-weight: 700;
  font-style: normal;
  font-display: swap;
}

body {
  font-family: "Lu Zhai Hebrew", Georgia, serif;
}
```

### XeLaTeX / LuaLaTeX (`fontspec`)
```latex
\newfontfamily\hebrewfont{LuZhaiHebrew-Regular.otf}[
  Path=./,
  BoldFont=LuZhaiHebrew-Bold.otf,
  Script=Hebrew
]
```

---

## Building from Source

Both weights (`.otf` and `.woff2`) are generated programmatically from a single self-contained Python script, [`build_lu_zhai_font.py`](build_lu_zhai_font.py):

```bash
# Dependencies: Python 3, numpy, fontTools, brotli
python3 build_lu_zhai_font.py          # builds Regular & Bold OTF + WOFF2
python3 build_lu_zhai_font.py --svg    # also exports Regular & Bold SVGs
```

---

## License & Attribution

Copyright &copy; 2026 **Tal Cohen** ([https://tal.forum2.org/](https://tal.forum2.org/) · `tal@forum2.org` · `tal.ayal.cohen@gmail.com`).

This font software is licensed under the **SIL Open Font License, Version 1.1** (see [`OFL.txt`](OFL.txt)), with Reserved Font Name `"Lu Zhai Hebrew"`.

> Although not required by the license, the designer kindly requests crediting **"Lu Zhai Hebrew, designed by Tal Cohen"** in any work that uses it.
