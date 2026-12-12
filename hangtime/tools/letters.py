"""Regenerate the small outline set used to cast the three menu signs.
Requires fonttools and brotli. The Rubik OFL is in the build's NOTICES.
"""
import json
from pathlib import Path
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont
from fontTools.pens.basePen import BasePen

ROOT = Path(__file__).resolve().parents[1]
font = TTFont(ROOT / "node_modules/@fontsource-variable/rubik/files/rubik-latin-wght-italic.woff2")
font = instantiateVariableFont(font, {"wght": 860})
chars = font.getBestCmap()
glyphs = font.getGlyphSet()


class Outline(BasePen):
    def __init__(self):
        super().__init__(glyphs)
        self.paths = []

    def _moveTo(self, p):
        self.paths.append([*map(round, p)])

    def _lineTo(self, p):
        self.paths[-1].extend(["L", *map(round, p)])

    def _qCurveToOne(self, c, p):
        self.paths[-1].extend(["Q", *map(round, c), *map(round, p)])

    def _closePath(self):
        pass


pieces = {}
for char in sorted(set("Play soloPlay a friendPractice0123456789HANGTIME")):
    name = chars[ord(char)]
    pen = Outline()
    glyphs[name].draw(pen)
    pieces[char] = [round(glyphs[name].width), pen.paths]

(ROOT / "src/letters.json").write_text(json.dumps(pieces, separators=(",", ":")) + "\n")
