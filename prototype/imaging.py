"""Decode temporary uploads, rasterize native coordinates and summarize confirmed tissue."""
import base64
import io
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from prototype.inference import decode_original
from src.central_nail_roi_review import rectangle_points
from src.local_color_features import convert_srgb
from src.local_nail_central_roi_experiment import central_rectangle
from src.local_nail_patch_extraction import raster_polygon
from src.nail_bed_annotation_pilot import polygon_points

SITES = ("eyelid", "nail")
MAX_PIXELS = 50_000_000


def decode_upload(payload: bytes, suffix: str, site: str) -> tuple[np.ndarray, str]:
    if site not in SITES:
        raise ValueError("Choose an anatomical site.")
    if suffix in {"dng", "heic", "heif"}:
        with TemporaryDirectory(prefix="aima-upload-") as work:
            path = Path(work) / ("original." + suffix)
            path.write_bytes(payload)
            rendered = decode_original(path)
            if rendered.stored.shape[0] * rendered.stored.shape[1] > MAX_PIXELS:
                raise ValueError("The image exceeds 50 megapixels.")
            rgb = rendered.stored if site == "eyelid" else rendered.managed()
        policy = ("oriented embedded DNG preview" if suffix == "dng" else "macOS ColorSync HEIC render")
    else:
        with Image.open(io.BytesIO(payload)) as image:
            if image.format not in {"JPEG","PNG","TIFF"} or image.mode != "RGB" or getattr(image,"n_frames",1) != 1:
                raise ValueError("Use a single 8-bit RGB JPEG, PNG or TIFF.")
            if math.prod(image.size) > MAX_PIXELS:
                raise ValueError("The image exceeds 50 megapixels.")
            profile = image.info.get("icc_profile")
            srgb = "srgb" in image.info or image.getexif().get_ifd(0x8769).get(0xa001) == 1
            oriented = ImageOps.exif_transpose(image)
            if site == "nail" and not profile and not srgb:
                raise ValueError("Nail color processing needs an embedded ICC profile or explicit sRGB tag. Upload the unmodified Camera original.")
            rgb = (convert_srgb(oriented, profile) if site == "nail" else np.asarray(oriented).copy())
            policy = "orientation-corrected RGB " + image.format
    return rgb, policy + (" · stored RGB" if site == "eyelid" else " · managed sRGB")


def polygon(rgb: np.ndarray, points: list) -> np.ndarray:
    h,w = rgb.shape[:2]
    checked = polygon_points(points, w, h, 3)
    vertices = [(int(math.floor(x+.5)), int(math.floor(y+.5))) for x,y in checked]
    if len(vertices) != len(set(vertices)) or any(x >= w or y >= h for x,y in vertices):
        raise ValueError("Each vertex must identify a distinct original-image pixel.")
    mask = raster_polygon(vertices, (w,h))
    if not mask.any() or mask.all():
        raise ValueError("Trace a nonempty region inside the image.")
    return mask


def proposal(plate: np.ndarray) -> list:
    return rectangle_points(central_rectangle(plate, .6))


def preview(array: np.ndarray, limit: int = 1100, binary: bool = False) -> str:
    image = Image.fromarray(array)
    image.thumbnail((limit,limit), Image.Resampling.NEAREST if binary else Image.Resampling.LANCZOS)
    out = io.BytesIO()
    image.save(out, format="PNG" if binary else "JPEG", **({} if binary else {"quality":88}))
    mime = "png" if binary else "jpeg"
    return f"data:image/{mime};base64," + base64.b64encode(out.getvalue()).decode("ascii")


def native_detail(rgb: np.ndarray) -> str:
    output = io.BytesIO()
    Image.fromarray(rgb).save(output, "PNG", compress_level=1)
    return "data:image/png;base64," + base64.b64encode(output.getvalue()).decode("ascii")


def views(rgb: np.ndarray, mask: np.ndarray, points: list) -> dict:
    height,width = mask.shape
    original = Image.fromarray(rgb)
    original.thumbnail((700,700))
    sx,sy = original.width/width,original.height/height
    line = [(round(x*sx),round(y*sy)) for x,y in points]
    overlay = original.copy()
    ImageDraw.Draw(overlay).line(line+[line[0]],fill=(84,239,207),width=3)
    y,x = np.nonzero(mask)
    crop = np.s_[y.min():y.max()+1, x.min():x.max()+1]
    isolated = np.where(mask[crop][:,:,None] != 0, rgb[crop], 0)
    return {"original":preview(np.asarray(original)), "overlay":preview(np.asarray(overlay)),
            "mask":preview(mask,700,True), "isolated":preview(isolated,650)}


def insights(rgb: np.ndarray, mask: np.ndarray) -> dict:
    pixels = rgb[mask > 0]
    encoded = cv2.cvtColor(pixels.reshape(-1,1,3),cv2.COLOR_RGB2LAB).reshape(-1,3)
    lab = encoded.astype(np.float64)
    lab[:,0] *= 100/255
    lab[:,1:] -= 128
    order = np.argsort(lab[:,0],kind="stable")
    indices = order[np.rint(np.linspace(0.1,0.9,5)*(len(order)-1)).astype(int)]
    return {"count":len(pixels), "median_lab":np.median(lab,axis=0).tolist(),
            "palette":["#%02x%02x%02x"%tuple(row) for row in pixels[indices]],
            "histograms":[np.histogram(lab[:,i],bins=20,range=limits)[0].tolist()
                          for i,limits in enumerate([(0,100),(-128,128),(-128,128)])]}
