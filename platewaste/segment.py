"""Zero-shot food segmentation: Grounding DINO finds each dish by name, SAM cuts out its pixels.

No training needed: the detector is prompted with the dish names on today's menu.
"""
from __future__ import annotations

import difflib
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image, ImageDraw
from transformers import (
    AutoModelForZeroShotObjectDetection,
    AutoProcessor,
    SamModel,
    SamProcessor,
)

DINO_ID = "IDEA-Research/grounding-dino-tiny"
SAM_ID = "facebook/sam-vit-base"
PLATE_LABEL = "plate"


@dataclass
class Region:
    label: str          # menu dish name (or "plate")
    score: float
    box: tuple[float, float, float, float]
    mask: np.ndarray    # bool, H x W

    @property
    def area(self) -> int:
        return int(self.mask.sum())


class FoodSegmenter:
    def __init__(self, device: str | None = None, box_threshold: float = 0.30, text_threshold: float = 0.25):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.dino_proc = AutoProcessor.from_pretrained(DINO_ID)
        self.dino = AutoModelForZeroShotObjectDetection.from_pretrained(DINO_ID).to(self.device).eval()
        self.sam_proc = SamProcessor.from_pretrained(SAM_ID)
        self.sam = SamModel.from_pretrained(SAM_ID).to(self.device).eval()

    # ---------- detection ----------
    @torch.no_grad()
    def _detect(self, image: Image.Image, prompts: list[str]):
        text = ". ".join(p.lower() for p in prompts) + "."
        inputs = self.dino_proc(images=image, text=text, return_tensors="pt").to(self.device)
        outputs = self.dino(**inputs)
        kwargs = dict(text_threshold=self.text_threshold, target_sizes=[image.size[::-1]])
        try:  # newer transformers
            res = self.dino_proc.post_process_grounded_object_detection(
                outputs, inputs.input_ids, threshold=self.box_threshold, **kwargs)[0]
        except TypeError:  # older transformers
            res = self.dino_proc.post_process_grounded_object_detection(
                outputs, inputs.input_ids, box_threshold=self.box_threshold, **kwargs)[0]
        labels = res.get("text_labels", res.get("labels"))
        return res["boxes"].cpu().tolist(), res["scores"].cpu().tolist(), list(labels)

    @torch.no_grad()
    def _masks(self, image: Image.Image, boxes: list[list[float]]) -> np.ndarray:
        inputs = self.sam_proc(image, input_boxes=[boxes], return_tensors="pt").to(self.device)
        out = self.sam(**inputs, multimask_output=False)
        masks = self.sam_proc.image_processor.post_process_masks(
            out.pred_masks.cpu(), inputs["original_sizes"].cpu(), inputs["reshaped_input_sizes"].cpu()
        )[0]  # (n_boxes, 1, H, W)
        return masks[:, 0].numpy().astype(bool)

    @staticmethod
    def _match(phrase: str, names: list[str]) -> str | None:
        phrase = phrase.lower().strip()
        for n in names:  # exact / substring first
            if n.lower() in phrase or phrase in n.lower():
                return n
        close = difflib.get_close_matches(phrase, [n.lower() for n in names], n=1, cutoff=0.5)
        if close:
            return next(n for n in names if n.lower() == close[0])
        return None

    def segment(self, image: Image.Image, dishes: dict[str, str] | list[str]) -> list[Region]:
        """Return one Region per dish found (masks of repeat detections merged), plus the plate if found.

        `dishes` maps each dish name to the words the detector is prompted with,
        e.g. {"dal": "lentil curry"}. A plain list uses the names as prompts.
        """
        image = image.convert("RGB")
        if not isinstance(dishes, dict):
            dishes = {d: d for d in dishes}
        prompt_to_name = {p: n for n, p in dishes.items()}
        prompt_to_name[PLATE_LABEL] = PLATE_LABEL
        prompts = list(prompt_to_name)
        boxes, scores, phrases = self._detect(image, prompts)
        if not boxes:
            return []
        masks = self._masks(image, boxes)

        merged: dict[str, Region] = {}
        for box, score, phrase, mask in zip(boxes, scores, phrases, masks):
            prompt = self._match(phrase, prompts)
            if prompt is None:
                continue
            name = prompt_to_name[prompt]
            if name in merged:
                r = merged[name]
                r.mask |= mask
                r.score = max(r.score, score)
            else:
                merged[name] = Region(name, float(score), tuple(box), mask.copy())

        # Food sits on the plate: don't let the plate mask double-count it.
        plate = merged.get(PLATE_LABEL)
        if plate is not None:
            food = np.zeros_like(plate.mask)
            for n, r in merged.items():
                if n != PLATE_LABEL:
                    food |= r.mask
            plate.mask = plate.mask | food  # plate = full plate footprint including food on it
        return list(merged.values())


PALETTE = [(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48),
           (145, 30, 180), (70, 240, 240), (240, 50, 230)]


def overlay(image: Image.Image, regions: list[Region]) -> Image.Image:
    """Draw coloured masks and labels over the photo for the demo."""
    base = np.array(image.convert("RGB"))
    out = base.copy()
    foods = [r for r in regions if r.label != PLATE_LABEL]
    for i, r in enumerate(foods):
        color = np.array(PALETTE[i % len(PALETTE)], dtype=np.uint16)
        out[r.mask] = ((out[r.mask].astype(np.uint16) + color) // 2).astype(np.uint8)
    img = Image.fromarray(out)
    draw = ImageDraw.Draw(img)
    for i, r in enumerate(foods):
        x0, y0, _, _ = r.box
        draw.text((x0 + 4, y0 + 4), f"{r.label} {r.score:.2f}", fill=PALETTE[i % len(PALETTE)])
    return img
