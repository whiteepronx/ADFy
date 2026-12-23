#!/usr/bin/env python3
"""scanfix: deterministic cleanup / repackaging for image-only scanned PDFs.

Plan example:

    src = batch one.pdf
    src extra = batch two.pdf

    Notes.pdf <- pg1-gray, pg2, extra:pg3-270deg
    Appendix.pdf <- extra:pg4..8
    discard <- pg3, extra:pg1..2

Defaults:
- source PDF page rotation is baked into the raster;
- output pages always have PDF rotation 0;
- automatic deskew is enabled;
- 90deg / 180deg / 270deg modifiers rotate clockwise;
- source grayscale/color character is preserved unless overridden;
- sigmoidal contrast + unsharp treatment is applied;
- only pages included in outputs are decoded / image-processed;
- output pages contain one JPEG and no OCR/text layer.

Dependencies:
    pip install pymupdf pillow numpy opencv-python
"""

from __future__ import annotations

import argparse
import io
import math
import os
import re
import sys
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import cv2
import pymupdf as fitz
import numpy as np
from PIL import Image, ImageFilter


# Processing constants -------------------------------------------------------

ANALYSIS_MAX_WIDTH = 1200
SPARSE_FOREGROUND_RATIO = 0.001
COARSE_MIN = -1.50
COARSE_MAX = +1.50
COARSE_STEP = 0.05
FINE_RADIUS = 0.08
FINE_STEP = 0.005

SIGMOID_STRENGTH = 7.0
SIGMOID_MIDPOINT = 0.5
UNSHARP_RADIUS = 1.1
JPEG_QUALITY = 94

RESERVED = {"src", "discard"}
ALIAS_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
PAGE_RE = re.compile(r"^pg(?P<first>\d+)(?:\.\.(?P<last>\d+))?$")


# Data ----------------------------------------------------------------------

class ScanfixError(Exception):
    pass


class PlanError(ScanfixError):
    pass


@dataclass(frozen=True)
class PageRef:
    source: str | None
    page: int
    mode: str | None = None       # None | "gray" | "color"
    rotation: int = 0             # 0 | 90 | 180 | 270
    deskew: bool = True


@dataclass(frozen=True)
class OutputSpec:
    path: Path
    pages: tuple[PageRef, ...]


@dataclass
class Plan:
    base_dir: Path
    sources: dict[str | None, Path]
    outputs: list[OutputSpec]
    discards: tuple[PageRef, ...]


@dataclass
class RasterPage:
    image: Image.Image
    dpi_x: float
    dpi_y: float


@dataclass(frozen=True)
class Analysis:
    binary: np.ndarray
    foreground_ratio: float
    sparse: bool


@dataclass(frozen=True)
class SkewResult:
    angle: float
    boundary: bool


@dataclass(frozen=True)
class Measurement:
    sparse: bool
    skew: SkewResult | None = None


@dataclass(frozen=True)
class ProcessedPage:
    jpeg: bytes
    width: int
    height: int
    dpi_x: float
    dpi_y: float


# Plan parser ----------------------------------------------------------------

def parse_plan(path: Path) -> Plan:
    path = path.resolve()
    base_dir = path.parent
    sources: dict[str | None, Path] = {}
    outputs: list[OutputSpec] = []
    discards: list[PageRef] = []

    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise PlanError(f"cannot read plan: {exc}") from exc

    for lineno, raw in enumerate(lines, 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue

        try:
            if re.match(r"^src(?:\s|=)", line):
                alias, src_path = parse_source(line)
                if alias in sources:
                    name = "default" if alias is None else alias
                    raise PlanError(f"source {name!r} is declared more than once")
                sources[alias] = resolve_path(base_dir, src_path)

            elif "<-" in line:
                lhs, rhs = (part.strip() for part in line.split("<-", 1))
                if not lhs or not rhs:
                    raise PlanError("expected '<target> <- <pages>'")

                refs: list[PageRef] = []
                for token in rhs.split(","):
                    refs.extend(parse_page_expr(token.strip()))

                if lhs == "discard":
                    for ref in refs:
                        if ref.mode is not None or ref.rotation or not ref.deskew:
                            raise PlanError("discard page references cannot have modifiers")
                    discards.extend(refs)
                else:
                    out_path = resolve_path(base_dir, lhs)
                    if out_path.suffix.lower() != ".pdf":
                        raise PlanError("output filename must end in .pdf")
                    outputs.append(OutputSpec(out_path, tuple(refs)))

            else:
                raise PlanError("expected a source declaration or '<pdf> <- <pages>'")

        except PlanError as exc:
            raise PlanError(f"{path.name}:{lineno}: {exc}") from exc

    if not sources:
        raise PlanError("plan declares no sources")
    if not outputs:
        raise PlanError("plan declares no outputs")

    return Plan(base_dir, sources, outputs, tuple(discards))


def parse_source(line: str) -> tuple[str | None, str]:
    left, sep, right = line.partition("=")
    if not sep or not right.strip():
        raise PlanError("invalid source declaration")

    words = left.strip().split()
    if words == ["src"]:
        alias = None
    elif len(words) == 2 and words[0] == "src":
        alias = words[1]
        if not ALIAS_RE.fullmatch(alias):
            raise PlanError(f"invalid source name {alias!r}")
        if alias in RESERVED:
            raise PlanError(f"{alias!r} is a reserved source name")
    else:
        raise PlanError("expected 'src = file.pdf' or 'src name = file.pdf'")

    return alias, right.strip()


def parse_page_expr(text: str) -> list[PageRef]:
    if not text:
        raise PlanError("empty page expression")

    source: str | None = None
    if ":" in text:
        source, text = text.split(":", 1)
        source = source.strip()
        if not ALIAS_RE.fullmatch(source):
            raise PlanError(f"invalid source name {source!r}")
        if source in RESERVED:
            raise PlanError(f"{source!r} is reserved")

    parts = text.split("-")
    match = PAGE_RE.fullmatch(parts[0])
    if not match:
        raise PlanError(f"invalid page expression {text!r}")

    first = int(match.group("first"))
    last = int(match.group("last") or first)
    if first < 1 or last < 1:
        raise PlanError("page numbers start at 1")
    if last < first:
        raise PlanError("page ranges must be ascending")

    mode: str | None = None
    rotation = 0
    deskew = True

    for mod in parts[1:]:
        if mod in {"gray", "color"}:
            if mode is not None:
                raise PlanError("page has more than one color-mode modifier")
            mode = mod
        elif mod in {"90deg", "180deg", "270deg"}:
            if rotation:
                raise PlanError("page has more than one rotation modifier")
            rotation = int(mod[:-3])
        elif mod == "nodeskew":
            if not deskew:
                raise PlanError("duplicate nodeskew modifier")
            deskew = False
        else:
            raise PlanError(f"unknown page modifier {mod!r}")

    return [PageRef(source, page, mode, rotation, deskew) for page in range(first, last + 1)]


def resolve_path(base_dir: Path, text: str) -> Path:
    path = Path(text).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve(strict=False)


# Image processing -----------------------------------------------------------

def normalize_mode(image: Image.Image) -> Image.Image:
    if image.mode == "L":
        return image.copy()
    if image.mode == "1":
        return image.convert("L")
    if image.mode == "RGB":
        return image.copy()
    if image.mode in {"RGBA", "LA"}:
        if image.mode == "LA":
            rgba = image.convert("RGBA")
        else:
            rgba = image
        bg = Image.new("RGBA", rgba.size, "white")
        bg.alpha_composite(rgba)
        return bg.convert("RGB")
    return image.convert("RGB")


def quarter_turn(page: RasterPage, degrees: int) -> RasterPage:
    """Rotate a page clockwise by 0/90/180/270 degrees."""
    if degrees == 0:
        return page
    ops = {
        90: Image.Transpose.ROTATE_270,
        180: Image.Transpose.ROTATE_180,
        270: Image.Transpose.ROTATE_90,
    }
    image = page.image.transpose(ops[degrees])
    if degrees in {90, 270}:
        return RasterPage(image, page.dpi_y, page.dpi_x)
    return RasterPage(image, page.dpi_x, page.dpi_y)


def flatten_pdf_rotation(page: RasterPage, pdf_rotation: int) -> RasterPage:
    # PDF /Rotate is clockwise, matching the DSL's quarter-turn convention.
    rotation = pdf_rotation % 360
    if rotation not in {0, 90, 180, 270}:
        raise ScanfixError(f"unsupported PDF page rotation: {pdf_rotation}")
    return quarter_turn(page, rotation)


def analyze_image(image: Image.Image) -> Analysis:
    gray = np.asarray(image.convert("L"))
    h, w = gray.shape
    if w > ANALYSIS_MAX_WIDTH:
        scale = ANALYSIS_MAX_WIDTH / w
        gray = cv2.resize(
            gray,
            (ANALYSIS_MAX_WIDTH, max(1, round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )

    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    h, w = binary.shape
    mx, my = round(w * 0.03), round(h * 0.03)
    if mx:
        binary[:, :mx] = 0
        binary[:, w - mx :] = 0
    if my:
        binary[:my, :] = 0
        binary[h - my :, :] = 0

    ratio = float(np.count_nonzero(binary)) / float(binary.size)
    return Analysis(binary, ratio, ratio < SPARSE_FOREGROUND_RATIO)


def _angles(start: float, stop: float, step: float) -> np.ndarray:
    count = int(round((stop - start) / step)) + 1
    return start + np.arange(count, dtype=np.float64) * step


def deskew_score(binary: np.ndarray, angle: float) -> float:
    h, w = binary.shape
    matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    rotated = cv2.warpAffine(
        binary,
        matrix,
        (w, h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    rows = np.count_nonzero(rotated, axis=1).astype(np.float64)
    diff = np.diff(rows)
    return float(np.dot(diff, diff))


def estimate_skew(analysis: Analysis) -> SkewResult:
    if analysis.sparse:
        raise ScanfixError("cannot estimate skew from a sparse page")

    coarse_angles = _angles(COARSE_MIN, COARSE_MAX, COARSE_STEP)
    coarse_scores = np.array([deskew_score(analysis.binary, a) for a in coarse_angles])
    coarse_i = int(np.argmax(coarse_scores))
    coarse_best = float(coarse_angles[coarse_i])
    coarse_boundary = coarse_i in {0, len(coarse_angles) - 1}

    fine_angles = _angles(coarse_best - FINE_RADIUS, coarse_best + FINE_RADIUS, FINE_STEP)
    fine_scores = np.array([deskew_score(analysis.binary, a) for a in fine_angles])
    fine_i = int(np.argmax(fine_scores))
    fine_best = float(fine_angles[fine_i])
    fine_boundary = fine_i in {0, len(fine_angles) - 1}

    # Keep output stable and readable despite floating point representation.
    return SkewResult(round(fine_best, 3), coarse_boundary or fine_boundary)


def apply_deskew(image: Image.Image, angle: float) -> Image.Image:
    if abs(angle) < 0.0005:
        return image
    fill = 255 if image.mode == "L" else (255, 255, 255)
    return image.rotate(
        angle,
        resample=Image.Resampling.BICUBIC,
        expand=False,
        fillcolor=fill,
    )


def apply_mode(image: Image.Image, mode: str | None) -> Image.Image:
    if mode == "gray":
        return image.convert("L")
    if mode == "color":
        return image.convert("RGB")
    return image


@lru_cache(maxsize=None)
def sigmoid_lut(
    strength: float = SIGMOID_STRENGTH,
    midpoint: float = SIGMOID_MIDPOINT,
) -> tuple[int, ...]:
    def sigmoid(x: float) -> float:
        return 1.0 / (1.0 + math.exp(strength * (midpoint - x)))

    lo, hi = sigmoid(0.0), sigmoid(1.0)
    return tuple(
        round(255.0 * (sigmoid(i / 255.0) - lo) / (hi - lo))
        for i in range(256)
    )


def sigmoidal_contrast(image: Image.Image) -> Image.Image:
    lut = sigmoid_lut()
    if image.mode == "RGB":
        return image.point(lut * 3)
    return image.point(lut)


def apply_unsharp(image: Image.Image) -> Image.Image:
    return image.filter(ImageFilter.UnsharpMask(radius=UNSHARP_RADIUS, percent=100, threshold=0))


def encode_page(page: RasterPage) -> ProcessedPage:
    image = normalize_mode(page.image)
    buf = io.BytesIO()
    image.save(
        buf,
        format="JPEG",
        quality=JPEG_QUALITY,
        dpi=(page.dpi_x, page.dpi_y),
    )
    return ProcessedPage(buf.getvalue(), image.width, image.height, page.dpi_x, page.dpi_y)


def format_ranges(pages: list[int]) -> str:
    if not pages:
        return ""
    pages = sorted(set(pages))
    chunks: list[str] = []
    start = prev = pages[0]
    for page in pages[1:]:
        if page == prev + 1:
            prev = page
            continue
        chunks.append(str(start) if start == prev else f"{start}-{prev}")
        start = prev = page
    chunks.append(str(start) if start == prev else f"{start}-{prev}")
    return ", ".join(chunks)


# Runner --------------------------------------------------------------------

class Runner:
    def __init__(self, plan: Plan, *, force: bool = False):
        self.plan = plan
        self.force = force
        self.documents: dict[str | None, fitz.Document] = {}
        self.warnings: list[str] = []
        self._warning_set: set[str] = set()
        # Only compact analysis results persist across outputs. Full-resolution
        # rasters and encoded pages are processed one page at a time.
        self._measurement_cache: dict[tuple[str | None, int, int], Measurement] = {}
        self._used_refs_by_source: dict[str | None, dict[int, list[PageRef]]] = {}
        self._output_counts: list[tuple[Path, int]] = []

    def run(self) -> None:
        try:
            self.open_sources()
            used, discarded = self.validate_plan()
            self.index_used_refs()
            self.warn_unused_pages(used, discarded)
            for output in self.plan.outputs:
                self.write_output(output)
        finally:
            self.close_sources()
        self.print_summary()

    def warn(self, message: str) -> None:
        if message not in self._warning_set:
            self._warning_set.add(message)
            self.warnings.append(message)

    def source_label(self, alias: str | None) -> str:
        return alias if alias is not None else self.plan.sources[None].name

    def open_sources(self) -> None:
        for alias, path in self.plan.sources.items():
            if not path.is_file():
                raise ScanfixError(f"source does not exist: {path}")
            try:
                doc = fitz.open(path)
            except Exception as exc:
                raise ScanfixError(f"cannot open source {path}: {exc}") from exc
            if not doc.is_pdf or doc.page_count == 0:
                doc.close()
                raise ScanfixError(f"source is not a non-empty PDF: {path}")
            self.documents[alias] = doc

    def close_sources(self) -> None:
        for doc in self.documents.values():
            doc.close()
        self.documents.clear()

    def validate_plan(self) -> tuple[set[tuple[str | None, int]], set[tuple[str | None, int]]]:
        used: set[tuple[str | None, int]] = set()
        discarded: set[tuple[str | None, int]] = set()

        outputs_seen: set[Path] = set()
        source_paths = {path.resolve(strict=False) for path in self.plan.sources.values()}

        for output in self.plan.outputs:
            if not output.pages:
                raise ScanfixError(f"output has no pages: {output.path}")
            out_path = output.path.resolve(strict=False)
            if out_path in outputs_seen:
                raise ScanfixError(f"output appears more than once: {output.path}")
            outputs_seen.add(out_path)
            if out_path in source_paths:
                raise ScanfixError(f"output would overwrite a source: {output.path}")
            if output.path.exists() and not self.force:
                raise ScanfixError(f"output already exists (use --force): {output.path}")

            for ref in output.pages:
                self.validate_ref(ref)
                used.add((ref.source, ref.page))

        for ref in self.plan.discards:
            self.validate_ref(ref)
            discarded.add((ref.source, ref.page))

        overlap = used & discarded
        if overlap:
            alias, page = sorted(overlap, key=lambda x: ((x[0] or ""), x[1]))[0]
            raise ScanfixError(f"{self.source_label(alias)} pg{page} is both used and discarded")

        return used, discarded

    def validate_ref(self, ref: PageRef) -> None:
        if ref.source not in self.documents:
            if ref.source is None:
                raise ScanfixError("bare page reference used but no default source is declared")
            raise ScanfixError(f"unknown source {ref.source!r}")
        count = self.documents[ref.source].page_count
        if ref.page > count:
            raise ScanfixError(
                f"{self.source_label(ref.source)} has {count} pages; pg{ref.page} was requested"
            )

    def index_used_refs(self) -> None:
        by_source: dict[str | None, dict[int, list[PageRef]]] = {}
        for output in self.plan.outputs:
            for ref in output.pages:
                pages = by_source.setdefault(ref.source, {})
                refs = pages.setdefault(ref.page, [])
                if ref not in refs:
                    refs.append(ref)
        self._used_refs_by_source = by_source

    def warn_unused_pages(
        self,
        used: set[tuple[str | None, int]],
        discarded: set[tuple[str | None, int]],
    ) -> None:
        # Unused/discarded pages are metadata-only: do not decode or analyze them.
        for alias, doc in self.documents.items():
            unused = [
                page
                for page in range(1, doc.page_count + 1)
                if (alias, page) not in used and (alias, page) not in discarded
            ]
            if unused:
                self.warn(f"{self.source_label(alias)}: unused pages {format_ranges(unused)}")

    def page_pdf_rotation(self, alias: str | None, page_num: int) -> int:
        return self.documents[alias][page_num - 1].rotation % 360

    @staticmethod
    def _rect_close(a: fitz.Rect, b: fitz.Rect, tol: float = 0.01) -> bool:
        return all(abs(x - y) <= tol for x, y in zip(tuple(a), tuple(b)))

    def extract_page(self, alias: str | None, page_num: int) -> RasterPage:
        doc = self.documents[alias]
        page = doc[page_num - 1]
        images = page.get_images(full=True)
        if len(images) != 1:
            raise ScanfixError(
                f"{self.source_label(alias)} pg{page_num}: expected exactly one raster image, "
                f"found {len(images)}"
            )

        xref = images[0][0]
        placements = page.get_image_rects(xref, transform=True)
        if len(placements) != 1:
            raise ScanfixError(
                f"{self.source_label(alias)} pg{page_num}: expected one placement of the page "
                f"image, found {len(placements)}"
            )
        image_rect, matrix = placements[0]
        media = page.mediabox
        matrix_tol = max(media.width, media.height, 1.0) * 1e-6
        if (
            not self._rect_close(image_rect, media)
            or abs(matrix.b) > matrix_tol
            or abs(matrix.c) > matrix_tol
            or matrix.a <= 0
            or matrix.d <= 0
        ):
            raise ScanfixError(
                f"{self.source_label(alias)} pg{page_num}: page image is not a single "
                "axis-aligned full-media-box raster"
            )

        info = doc.extract_image(xref)
        try:
            with Image.open(io.BytesIO(info["image"])) as opened:
                image = normalize_mode(opened)
        except Exception as exc:
            raise ScanfixError(
                f"{self.source_label(alias)} pg{page_num}: cannot decode page image: {exc}"
            ) from exc

        if info.get("ext", "").lower() not in {"jpg", "jpeg"}:
            self.warn(
                f"{self.source_label(alias)} pg{page_num}: source raster is "
                f"{info.get('ext', 'unknown')}, not JPEG"
            )

        # First create physical metadata in the raw PDF media-box orientation.
        dpi_x = image.width / media.width * 72.0
        dpi_y = image.height / media.height * 72.0
        raster = RasterPage(image, dpi_x, dpi_y)

        # Reproduce the page's visible orientation in pixels and thereafter forget /Rotate.
        raster = flatten_pdf_rotation(raster, page.rotation)

        # Recalculate against the visually oriented page rectangle. This also handles 90/270 swaps.
        visible = page.rect
        dpi_x = raster.image.width / visible.width * 72.0
        dpi_y = raster.image.height / visible.height * 72.0
        return RasterPage(raster.image, dpi_x, dpi_y)

    def measurement_key(self, ref: PageRef) -> tuple[str | None, int, int]:
        # Color conversion happens after deskew, so only the manual orientation modifier
        # affects the pixels used for analysis.
        return ref.source, ref.page, ref.rotation

    def measure_ref(
        self,
        ref: PageRef,
        *,
        page: RasterPage | None = None,
        require_skew: bool,
    ) -> Measurement:
        key = self.measurement_key(ref)
        cached = self._measurement_cache.get(key)
        if cached is not None and (cached.sparse or cached.skew is not None or not require_skew):
            return cached

        if page is None:
            page = self.extract_page(ref.source, ref.page)
            if ref.rotation:
                page = quarter_turn(page, ref.rotation)

        analysis = analyze_image(page.image)
        if analysis.sparse:
            measured = Measurement(sparse=True)
        elif require_skew:
            measured = Measurement(sparse=False, skew=estimate_skew(analysis))
        else:
            measured = Measurement(sparse=False)
        self._measurement_cache[key] = measured
        return measured

    def sparse_reference_candidates(self, ref: PageRef) -> list[PageRef]:
        target_pdf_rotation = self.page_pdf_rotation(ref.source, ref.page)
        pages = self._used_refs_by_source.get(ref.source, {})
        candidates: list[PageRef] = []

        for page_num, refs in pages.items():
            if page_num == ref.page:
                continue
            if self.page_pdf_rotation(ref.source, page_num) != target_pdf_rotation:
                continue

            # Match the manual orientation correction too. A nodeskew reference is
            # deliberately excluded because its skew estimate may be untrustworthy.
            candidate = next(
                (item for item in refs if item.rotation == ref.rotation and item.deskew),
                None,
            )
            if candidate is not None:
                candidates.append(candidate)

        candidates.sort(key=lambda item: (abs(item.page - ref.page), item.page))
        return candidates

    def infer_sparse_skew(self, ref: PageRef) -> float | None:
        angles: list[float] = []
        for candidate in self.sparse_reference_candidates(ref):
            measured = self.measure_ref(candidate, require_skew=True)
            if measured.sparse or measured.skew is None or measured.skew.boundary:
                continue
            angles.append(measured.skew.angle)
            if len(angles) == 3:
                break

        if not angles:
            return None
        return round(float(np.median(angles)), 3)

    def sparse_reference_label(self, ref: PageRef) -> str:
        label = f"nearby used pages with /Rotate {self.page_pdf_rotation(ref.source, ref.page)}"
        if ref.rotation:
            label += f" and {ref.rotation}deg modifier"
        return label

    def resolve_deskew(self, ref: PageRef, measured: Measurement) -> float:
        label = f"{self.source_label(ref.source)} pg{ref.page}"

        if measured.sparse:
            if not ref.deskew:
                self.warn(f"{label}: sparse (potentially blank); deskew disabled")
                return 0.0
            angle = self.infer_sparse_skew(ref)
            reference_label = self.sparse_reference_label(ref)
            if angle is None:
                self.warn(
                    f"{label}: sparse (potentially blank); no usable {reference_label}, "
                    "using 0°"
                )
                return 0.0
            self.warn(
                f"{label}: sparse (potentially blank); deskew {angle:+.3f}° "
                f"inferred from {reference_label}"
            )
            return angle

        if not ref.deskew:
            return 0.0

        if measured.skew is None:
            raise ScanfixError("internal error: deskew measurement is missing")
        if measured.skew.boundary:
            self.warn(
                f"{label}: deskew search reached a boundary; "
                f"applying {measured.skew.angle:+.3f}°"
            )
        return measured.skew.angle

    def process_page(self, ref: PageRef) -> ProcessedPage:
        # Full-resolution raster data is intentionally local to this call.
        page = self.extract_page(ref.source, ref.page)
        if ref.rotation:
            page = quarter_turn(page, ref.rotation)

        # Analyze every included page even when deskew is disabled, so sparse
        # included pages remain visible in the warnings.
        measured = self.measure_ref(ref, page=page, require_skew=ref.deskew)
        angle = self.resolve_deskew(ref, measured)
        if ref.deskew:
            page = replace(page, image=apply_deskew(page.image, angle))

        image = apply_mode(page.image, ref.mode)
        image = sigmoidal_contrast(image)
        image = apply_unsharp(image)
        page = replace(page, image=image)
        return encode_page(page)

    def write_output(self, spec: OutputSpec) -> None:
        tmp = spec.path.with_name(spec.path.name + ".scanfix-tmp.pdf")
        try:
            spec.path.parent.mkdir(parents=True, exist_ok=True)
            if tmp.exists():
                tmp.unlink()

            out = fitz.open()
            try:
                for ref in spec.pages:
                    processed = self.process_page(ref)
                    width_pt = processed.width / processed.dpi_x * 72.0
                    height_pt = processed.height / processed.dpi_y * 72.0
                    page = out.new_page(width=width_pt, height=height_pt)
                    page.insert_image(page.rect, stream=processed.jpeg, keep_proportion=False)
                out.save(tmp, garbage=4, deflate=True)
            finally:
                out.close()

            os.replace(tmp, spec.path)
        except ScanfixError:
            if tmp.exists():
                tmp.unlink()
            raise
        except Exception as exc:
            if tmp.exists():
                tmp.unlink()
            raise ScanfixError(f"cannot write output {spec.path}: {exc}") from exc

        self._output_counts.append((spec.path, len(spec.pages)))

    def print_summary(self) -> None:
        print("Created:")
        for path, count in self._output_counts:
            print(f"  {path}  ({count} page{'s' if count != 1 else ''})")

        if self.warnings:
            print("\nWarnings:")
            for warning in self.warnings:
                print(f"  WARNING: {warning}")
        print(f"\nDone: {len(self._output_counts)} PDF(s), {len(self.warnings)} warning(s)")


# CLI -----------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Clean and repackage image-only scanned PDFs")
    parser.add_argument("plan", type=Path, help="scanfix plan file")
    parser.add_argument("--force", action="store_true", help="overwrite existing output PDFs")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        Runner(parse_plan(args.plan), force=args.force).run()
        return 0
    except (ScanfixError, PlanError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("ERROR: interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
