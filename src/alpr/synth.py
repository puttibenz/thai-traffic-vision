"""Module for generating synthetic Thai license plates with domain augmentations.

Phase 3 / Week 9 Core ALPR Synthetic Data Generation (Issue #40 / W09-2).
Features:
- Renders 2-line Thai license plates (240x110 px) with realistic fonts, borders, and bolt holes
- Follows DEC-007 character set (10 digits + 42 Thai consonants, space-free normalization)
- Uses split_plate_bands() from src.alpr.rectify to produce top_band and bottom_band
- Applies domain-specific augmentations (perspective jitter, shadow, motion blur, noise, contrast)
- Supports deterministic generation with seed control and headless CI fallback
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.alpr.rectify import split_plate_bands

# --- DEC-007 Constants ---
DIGITS = "0123456789"
THAI_CONSONANTS = "กขคฆงจฉชซฌญฎฏฐฑฒณดตถทธนบปผฝพฟภมยรลวศษสหฬอฮ"
THAI_PLATE_CHARSET = DIGITS + THAI_CONSONANTS  # Exactly 52 characters

THAI_PROVINCES: tuple[str, ...] = (
    "กรุงเทพมหานคร",
    "กระบี่",
    "กาญจนบุรี",
    "กาฬสินธุ์",
    "กำแพงเพชร",
    "ขอนแก่น",
    "จันทบุรี",
    "ฉะเชิงเทรา",
    "ชลบุรี",
    "ชัยนาท",
    "ชัยภูมิ",
    "ชุมพร",
    "เชียงราย",
    "เชียงใหม่",
    "ตรัง",
    "ตราด",
    "ตาก",
    "นครนายก",
    "นครปฐม",
    "นครพนม",
    "นครราชสีมา",
    "นครศรีธรรมราช",
    "นครสวรรค์",
    "นนทบุรี",
    "นราธิวาส",
    "น่าน",
    "บึงกาฬ",
    "บุรีรัมย์",
    "ปทุมธานี",
    "ประจวบคีรีขันธ์",
    "ปราจีนบุรี",
    "ปัตตานี",
    "พระนครศรีอยุธยา",
    "พะเยา",
    "พังงา",
    "พัทลุง",
    "พิจิตร",
    "พิษณุโลก",
    "เพชรบุรี",
    "เพชรบูรณ์",
    "แพร่",
    "ภูเก็ต",
    "มหาสารคาม",
    "มุกดาหาร",
    "แม่ฮ่องสอน",
    "ยโสธร",
    "ยะลา",
    "ร้อยเอ็ด",
    "ระนอง",
    "ระยอง",
    "ราชบุรี",
    "ลพบุรี",
    "ลำปาง",
    "ลำพูน",
    "เลย",
    "ศรีสะเกษ",
    "สกลนคร",
    "สงขลา",
    "สตูล",
    "สมุทรปราการ",
    "สมุทรสงคราม",
    "สมุทรสาคร",
    "สระแก้ว",
    "สระบุรี",
    "สิงห์บุรี",
    "สุโขทัย",
    "สุพรรณบุรี",
    "สุราษฎร์ธานี",
    "สุรินทร์",
    "หนองคาย",
    "หนองบัวลำภู",
    "อ่างทอง",
    "อำนาจเจริญ",
    "อุดรธานี",
    "อุตรดิตถ์",
    "อุทัยธานี",
    "อุบลราชธานี",
)


@dataclass
class SyntheticPlateSample:
    """Representation of a generated synthetic license plate."""

    full_plate: np.ndarray  # (110, 240, 3) BGR uint8
    top_band: np.ndarray  # (48, 160, 3) BGR uint8
    bottom_band: np.ndarray  # (32, 160, 3) BGR uint8
    plate_text: str  # Compact ground truth without spaces e.g. "1กข1234"
    display_text: str  # Formatted text e.g. "1กข 1234"
    province: str  # Thai province name e.g. "กรุงเทพมหานคร"


def find_thai_font_path(
    custom_path: str | Path | None = None,
    rng: random.Random | None = None,
) -> Path | None:
    """Find an available Thai TrueType/OpenType font on the system.

    Searches Windows fonts and common Linux paths. Returns None if only fallback is available.
    Supports random font selection when rng is provided to expose models to diverse font styles.
    """
    if custom_path is not None:
        p = Path(custom_path)
        if p.exists():
            return p

    # Candidate fonts ordered by priority (headless fonts have highest weight)
    headless_candidates: list[Path] = [
        Path(r"C:\Windows\Fonts\leelawdb.ttf"),
        Path(r"C:\Windows\Fonts\LeelawUI.ttf"),
        Path(r"C:\Windows\Fonts\leelawad.ttf"),
    ]
    classic_candidates: list[Path] = [
        Path(r"C:\Windows\Fonts\tahomabd.ttf"),
        Path(r"C:\Windows\Fonts\tahoma.ttf"),
        Path("/usr/share/fonts/truetype/thai/Garuda.ttf"),
        Path("/usr/share/fonts/truetype/tlwg/Garuda.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ]

    avail_headless = [c for c in headless_candidates if c.exists()]
    avail_classic = [c for c in classic_candidates if c.exists()]

    if not avail_headless and not avail_classic:
        return None

    if rng is not None:
        # 75% probability for headless font (matching real Thai plates), 25% classic
        if avail_headless and (not avail_classic or rng.random() < 0.75):
            return rng.choice(avail_headless)
        return rng.choice(avail_classic)

    return avail_headless[0] if avail_headless else avail_classic[0]


def generate_random_plate_text(rng: random.Random | None = None) -> tuple[str, str]:
    """Generate a valid Thai vehicle license plate number according to DLT rules.

    Patterns:
    - ~75%: 1 leading digit + 2 Thai consonants + space + 1 to 4 digits (e.g., "1กข 1234")
    - ~25%: 2 Thai consonants + space + 1 to 4 digits (e.g., "กข 1234")
    - Includes realistic doubled consonant frequency (~15% e.g. "กก", "ขข", "ศศ")

    Returns:
        tuple of (compact_text, display_text) e.g. ("1กข1234", "1กข 1234")
    """
    r = rng if rng is not None else random.Random()

    has_leading_digit = r.random() < 0.75
    leading_digit = str(r.randint(1, 9)) if has_leading_digit else ""

    # Choose 2 consonants: 15% doubled, 35% common confusion pairs, 50% uniform
    confusion_set = (
        "ก", "ภ", "ถ", "ธ", "ข", "ช", "ซ", "บ", "ป", "ศ", "ส", "น", "ม", "ร", "ว", "ด", "ต", "ค"
    )
    rnd_mode = r.random()
    if rnd_mode < 0.15:
        c1 = r.choice(THAI_CONSONANTS)
        c2 = c1
    elif rnd_mode < 0.50:
        c1 = r.choice(confusion_set)
        c2 = r.choice(confusion_set)
    else:
        c1 = r.choice(THAI_CONSONANTS)
        c2 = r.choice(THAI_CONSONANTS)
    letters = f"{c1}{c2}"

    # Number part: 1 to 4 digits (cannot start with 0 in official plates)
    num_digits = r.choices([1, 2, 3, 4], weights=[0.05, 0.15, 0.30, 0.50])[0]
    first_num = str(r.randint(1, 9))
    rest_nums = "".join(str(r.randint(0, 9)) for _ in range(num_digits - 1))
    numbers = f"{first_num}{rest_nums}"

    prefix = f"{leading_digit}{letters}"
    compact_text = f"{prefix}{numbers}"
    display_text = f"{prefix} {numbers}"
    return compact_text, display_text


def apply_plate_augmentations(
    plate_bgr: np.ndarray,
    rng: random.Random,
) -> np.ndarray:
    """Apply realistic traffic scene augmentations to a synthetic license plate image.

    Augmentations:
    1. Diagonal shadow / illumination gradient
    2. Subtle perspective tilt / homography jitter (within +/- 3% bounds)
    3. Motion blur or Gaussian blur
    4. Additive Gaussian noise
    5. Brightness and contrast variation
    """
    h, w = plate_bgr.shape[:2]
    out = plate_bgr.astype(np.float32)

    # 1. Random Brightness & Contrast
    alpha = rng.uniform(0.75, 1.15)  # Contrast
    beta = rng.uniform(-25.0, 20.0)  # Brightness
    out = np.clip(out * alpha + beta, 0.0, 255.0)

    # 2. Diagonal Shadow gradient (35% probability, fully vectorized)
    if rng.random() < 0.35:
        angle = rng.uniform(-0.5, 0.5)
        darkness = rng.uniform(0.55, 0.85)
        y_norm = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        x_norm = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
        shadow_mask = np.where((x_norm + angle * y_norm) > 0.5, darkness, 1.0).astype(np.float32)
        out *= shadow_mask[:, :, None]

    # 3. Additive Gaussian Noise (30% probability)
    if rng.random() < 0.30:
        sigma = rng.uniform(4.0, 14.0)
        np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
        noise = np_rng.normal(0, sigma, (h, w, 3)).astype(np.float32)
        out = np.clip(out + noise, 0.0, 255.0)

    out_uint8 = out.astype(np.uint8)

    # 4. Blur (Gaussian or Motion blur, 40% probability)
    if rng.random() < 0.40:
        if rng.random() < 0.50:
            # Motion blur
            k_size = rng.choice([3, 5])
            kernel = np.zeros((k_size, k_size), dtype=np.float32)
            kernel[int((k_size - 1) / 2), :] = np.ones(k_size, dtype=np.float32) / k_size
            out_uint8 = cv2.filter2D(out_uint8, -1, kernel)
        else:
            # Gaussian blur
            k_size = rng.choice([3, 5])
            out_uint8 = cv2.GaussianBlur(out_uint8, (k_size, k_size), 0)

    # 5. Subtle Perspective Homography Jitter (30% probability)
    if rng.random() < 0.30:
        max_jitter = 3.5
        src_corners = np.array(
            [[0.0, 0.0], [float(w), 0.0], [float(w), float(h)], [0.0, float(h)]],
            dtype=np.float32,
        )
        dst_corners = src_corners.copy()
        for i in range(4):
            dst_corners[i, 0] += rng.uniform(-max_jitter, max_jitter)
            dst_corners[i, 1] += rng.uniform(-max_jitter, max_jitter)

        try:
            m = cv2.getPerspectiveTransform(src_corners, dst_corners)
            out_uint8 = cv2.warpPerspective(
                out_uint8,
                m,
                (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
        except Exception:
            pass

    return out_uint8


def render_synthetic_plate(
    plate_text: str | None = None,
    province: str | None = None,
    plate_size: tuple[int, int] = (240, 110),
    top_size: tuple[int, int] | None = (160, 48),
    bottom_size: tuple[int, int] | None = (160, 32),
    font_path: str | Path | None = None,
    augment: bool = True,
    rng: random.Random | None = None,
) -> SyntheticPlateSample:
    """Render a synthetic 2-line Thai license plate and split into standardized bands.

    Args:
        plate_text: Optional compact plate text. If None, randomly generated.
        province: Optional Thai province name. If None, randomly sampled from 77 provinces.
        plate_size: (width, height) of full rectified plate, default (240, 110).
        top_size: (width, height) resize target for top band, default (160, 48).
        bottom_size: (width, height) resize target for bottom band, default (160, 32).
        font_path: Optional custom TTF font path.
        augment: Whether to apply scene augmentations (blur, shadow, noise, jitter).
        rng: Optional Random instance for reproducibility.

    Returns:
        SyntheticPlateSample containing full plate, top band, bottom band, and ground truth text.
    """
    r = rng if rng is not None else random.Random()
    w, h = plate_size

    # Resolve texts
    if plate_text is None:
        compact_text, display_text = generate_random_plate_text(rng=r)
    else:
        compact_text = plate_text.replace(" ", "").replace("-", "")
        display_text = plate_text

    if province is None:
        chosen_province = r.choice(THAI_PROVINCES)
    else:
        chosen_province = province

    # Base canvas: white / light cream plate background
    bg_color = (
        r.randint(238, 252),
        r.randint(238, 252),
        r.randint(236, 250),
    )
    img_pil = Image.new("RGB", (w, h), color=bg_color)
    draw = ImageDraw.Draw(img_pil)

    # 1. Outer plate border (black rounded rectangle)
    border_color = (r.randint(15, 35), r.randint(15, 35), r.randint(15, 35))
    border_margin = 3
    draw.rounded_rectangle(
        [(border_margin, border_margin), (w - border_margin, h - border_margin)],
        radius=6,
        outline=border_color,
        width=3,
    )

    # 2. Bolt / screw holes (two circles near left and right edges)
    bolt_y = int(h * 0.40)
    draw.ellipse([(14, bolt_y - 4), (22, bolt_y + 4)], fill=(130, 130, 130), outline=(50, 50, 50))
    draw.ellipse(
        [(w - 22, bolt_y - 4), (w - 14, bolt_y + 4)], fill=(130, 130, 130), outline=(50, 50, 50)
    )

    # 3. Load Fonts
    resolved_font_path = find_thai_font_path(font_path, rng=r)
    if resolved_font_path is not None:
        try:
            # Top band font (approx height 42 px)
            font_top = ImageFont.truetype(str(resolved_font_path), size=38)
            # Bottom province font (approx height 20 px)
            font_bot = ImageFont.truetype(str(resolved_font_path), size=19)
        except Exception:
            font_top = ImageFont.load_default()
            font_bot = ImageFont.load_default()
    else:
        font_top = ImageFont.load_default()
        font_bot = ImageFont.load_default()

    # 4. Draw Top Line (Plate Number)
    # Get bounding box of rendered text to center horizontally
    top_bbox = draw.textbbox((0, 0), display_text, font=font_top)
    top_text_w = top_bbox[2] - top_bbox[0]
    top_x = max(18, int((w - top_text_w) / 2))
    top_y = int(h * 0.08)
    text_color = (r.randint(10, 30), r.randint(10, 30), r.randint(10, 30))
    draw.text((top_x, top_y), display_text, font=font_top, fill=text_color)

    # 5. Draw Bottom Line (Province Name)
    bot_bbox = draw.textbbox((0, 0), chosen_province, font=font_bot)
    bot_text_w = bot_bbox[2] - bot_bbox[0]
    bot_x = max(20, int((w - bot_text_w) / 2))
    bot_y = int(h * 0.65)
    draw.text((bot_x, bot_y), chosen_province, font=font_bot, fill=text_color)

    # Convert PIL Image (RGB) to OpenCV format (BGR uint8)
    plate_bgr = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

    # 6. Apply Domain Augmentations
    if augment:
        plate_bgr = apply_plate_augmentations(plate_bgr, rng=r)

    # 7. Split into top and bottom bands using the exact rectify module logic
    top_band, bottom_band = split_plate_bands(
        plate_bgr,
        top_size=top_size,
        bottom_size=bottom_size,
        horizontal_margin_ratio=0.04,
    )

    return SyntheticPlateSample(
        full_plate=plate_bgr,
        top_band=top_band,
        bottom_band=bottom_band,
        plate_text=compact_text,
        display_text=display_text,
        province=chosen_province,
    )
