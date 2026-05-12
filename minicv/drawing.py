"""Drawing primitives on NumPy arrays."""
import numpy as np
from .utils import _validate_image


def draw_point(img, x, y, color=255, thickness=1):
    """Draw a point.

    Parameters
    ----------
    img : np.ndarray
        Image to draw on (modified in-place).
    x, y : int
        Coordinates.
    color : int or tuple
        Grayscale scalar or RGB tuple.
    thickness : int
        Point radius.
    """
    _validate_image(img)
    H, W = img.shape[:2]
    for dy in range(-thickness + 1, thickness):
        for dx in range(-thickness + 1, thickness):
            py, px = y + dy, x + dx
            if 0 <= py < H and 0 <= px < W:
                img[py, px] = color


def draw_line(img, x0, y0, x1, y1, color=255, thickness=1):
    """Draw line using Bresenham algorithm.

    Parameters
    ----------
    img : np.ndarray
        Image to draw on.
    x0, y0, x1, y1 : int
        Line endpoints.
    color : int or tuple
        Line color.
    thickness : int
        Line thickness.
    """
    _validate_image(img)
    H, W = img.shape[:2]
    dx, dy = abs(x1 - x0), abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy

    while True:
        for dy_t in range(-thickness // 2, thickness // 2 + 1):
            for dx_t in range(-thickness // 2, thickness // 2 + 1):
                py, px = y0 + dy_t, x0 + dx_t
                if 0 <= py < H and 0 <= px < W:
                    img[py, px] = color
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x0 += sx
        if e2 < dx:
            err += dx
            y0 += sy


def draw_rectangle(img, x, y, w, h, color=255, thickness=1, filled=False):
    """Draw rectangle.

    Parameters
    ----------
    img : np.ndarray
        Image to draw on.
    x, y : int
        Top-left corner.
    w, h : int
        Width and height.
    color : int or tuple
        Rectangle color.
    thickness : int
        Border thickness (ignored if filled).
    filled : bool
        Fill the rectangle.
    """
    _validate_image(img)
    H, W = img.shape[:2]
    x2, y2 = min(x + w, W), min(y + h, H)
    x, y = max(x, 0), max(y, 0)

    if filled:
        img[y:y2, x:x2] = color
    else:
        for i in range(thickness):
            yy = [y + i, y2 - 1 - i]
            xx = [x + i, x2 - 1 - i]
            for yy_i in yy:
                if 0 <= yy_i < H:
                    img[yy_i, x:x2] = color
            for xx_i in xx:
                if 0 <= xx_i < W:
                    img[y:y2, xx_i] = color


def draw_polygon(img, points, color=255, thickness=1, filled=False):
    """Draw polygon.

    Parameters
    ----------
    img : np.ndarray
        Image to draw on.
    points : list of tuple
        Polygon vertices.
    color : int or tuple
        Polygon color.
    thickness : int
        Border thickness.
    filled : bool
        Fill polygon.
    """
    _validate_image(img)
    H, W = img.shape[:2]
    n = len(points)
    for i in range(n):
        x0, y0 = points[i]
        x1, y1 = points[(i + 1) % n]
        draw_line(img, x0, y0, x1, y1, color, thickness)

    if filled:
        # Scanline fill
        ys = [p[1] for p in points]
        y_min, y_max = max(min(ys), 0), min(max(ys), H - 1)
        for y in range(y_min, y_max + 1):
            intersections = []
            for i in range(n):
                x0, y0 = points[i]
                x1, y1 = points[(i + 1) % n]
                if (y0 <= y < y1) or (y1 <= y < y0):
                    if y1 != y0:
                        x_int = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
                        intersections.append(x_int)
            intersections.sort()
            for i in range(0, len(intersections), 2):
                if i + 1 < len(intersections):
                    x_start = max(int(np.ceil(intersections[i])), 0)
                    x_end = min(int(np.floor(intersections[i + 1])), W - 1)
                    if x_start <= x_end:
                        img[y, x_start:x_end + 1] = color


def draw_text(img, text, x, y, font_scale=1.0, color=255, thickness=1):
    """Draw text (simplified bitmap font).

    Parameters
    ----------
    img : np.ndarray
        Image to draw on.
    text : str
        Text to draw.
    x, y : int
        Position (top-left).
    font_scale : float
        Scale factor.
    color : int or tuple
        Text color.
    thickness : int
        Thickness multiplier.
    """
    _validate_image(img)
    H, W = img.shape[:2]

    # Simple 3x5 bitmap font for digits and uppercase letters
    font = {
        'A': [0b010, 0b101, 0b111, 0b101, 0b101],
        'B': [0b110, 0b101, 0b110, 0b101, 0b110],
        'C': [0b011, 0b100, 0b100, 0b100, 0b011],
        'D': [0b110, 0b101, 0b101, 0b101, 0b110],
        'E': [0b111, 0b100, 0b111, 0b100, 0b111],
        'F': [0b111, 0b100, 0b110, 0b100, 0b100],
        'G': [0b011, 0b100, 0b101, 0b101, 0b011],
        'H': [0b101, 0b101, 0b111, 0b101, 0b101],
        'I': [0b111, 0b010, 0b010, 0b010, 0b111],
        'J': [0b001, 0b001, 0b001, 0b101, 0b010],
        'K': [0b101, 0b101, 0b110, 0b101, 0b101],
        'L': [0b100, 0b100, 0b100, 0b100, 0b111],
        'M': [0b101, 0b111, 0b101, 0b101, 0b101],
        'N': [0b101, 0b111, 0b111, 0b101, 0b101],
        'O': [0b010, 0b101, 0b101, 0b101, 0b010],
        'P': [0b110, 0b101, 0b110, 0b100, 0b100],
        'Q': [0b010, 0b101, 0b101, 0b010, 0b001],
        'R': [0b110, 0b101, 0b110, 0b101, 0b101],
        'S': [0b011, 0b100, 0b010, 0b001, 0b110],
        'T': [0b111, 0b010, 0b010, 0b010, 0b010],
        'U': [0b101, 0b101, 0b101, 0b101, 0b011],
        'V': [0b101, 0b101, 0b101, 0b101, 0b010],
        'W': [0b101, 0b101, 0b101, 0b111, 0b101],
        'X': [0b101, 0b101, 0b010, 0b101, 0b101],
        'Y': [0b101, 0b101, 0b010, 0b010, 0b010],
        'Z': [0b111, 0b001, 0b010, 0b100, 0b111],
        '0': [0b010, 0b101, 0b101, 0b101, 0b010],
        '1': [0b010, 0b110, 0b010, 0b010, 0b111],
        '2': [0b110, 0b001, 0b010, 0b100, 0b111],
        '3': [0b110, 0b001, 0b010, 0b001, 0b110],
        '4': [0b101, 0b101, 0b111, 0b001, 0b001],
        '5': [0b111, 0b100, 0b110, 0b001, 0b110],
        '6': [0b010, 0b100, 0b110, 0b101, 0b010],
        '7': [0b111, 0b001, 0b010, 0b010, 0b010],
        '8': [0b010, 0b101, 0b010, 0b101, 0b010],
        '9': [0b010, 0b101, 0b011, 0b001, 0b010],
        ' ': [0b000, 0b000, 0b000, 0b000, 0b000],
    }

    char_w, char_h = 3, 5
    scale = max(1, int(font_scale))
    spacing = 1

    cx = x
    for ch in text.upper():
        if ch not in font:
            cx += (char_w + spacing) * scale
            continue
        bitmap = font[ch]
        for row in range(char_h):
            for col in range(char_w):
                if (bitmap[row] >> (char_w - 1 - col)) & 1:
                    for dy in range(scale):
                        for dx in range(scale):
                            py = y + row * scale + dy
                            px = cx + col * scale + dx
                            if 0 <= py < H and 0 <= px < W:
                                for _ in range(thickness):
                                    img[py, px] = color
        cx += (char_w + spacing) * scale
