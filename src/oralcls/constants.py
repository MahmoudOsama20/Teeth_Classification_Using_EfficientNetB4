"""Single source of truth for class labels.

Label meanings follow the paper that introduced the Mouth and Oral Diseases (MOD) dataset:
Rashid et al., "Mouth and oral disease classification using InceptionResNetV2 method",
Multimedia Tools and Applications 83 (2024), doi:10.1007/s11042-023-16776-x.

The order of CLASS_NAMES is the alphabetical folder order, which is also what
torchvision ImageFolder and Keras image_dataset_from_directory produce. Never reorder it:
model output index i always means CLASS_NAMES[i].
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ClassInfo:
    code: str
    name: str
    malignant: bool  # drives the "see a specialist promptly" referral flag in the app

    @property
    def in_a_sentence(self) -> str:
        """The name without the part in brackets, such as "canker sores"."""
        return self.name.split(" (")[0].lower()


CLASS_INFO: tuple[ClassInfo, ...] = (
    ClassInfo("CaS", "Canker sores (aphthous ulcers)", malignant=False),
    ClassInfo("CoS", "Cold sores (herpes labialis)", malignant=False),
    ClassInfo("Gum", "Gingivostomatitis", malignant=False),
    ClassInfo("MC", "Mouth cancer", malignant=True),
    ClassInfo("OC", "Oral cancer", malignant=True),
    ClassInfo("OLP", "Oral lichen planus", malignant=False),
    ClassInfo("OT", "Oral thrush (oral candidiasis)", malignant=False),
)

CLASS_NAMES: tuple[str, ...] = tuple(c.code for c in CLASS_INFO)
NUM_CLASSES: int = len(CLASS_NAMES)
CODE_TO_INDEX: dict[str, int] = {c: i for i, c in enumerate(CLASS_NAMES)}
MALIGNANT_INDICES: tuple[int, ...] = tuple(i for i, c in enumerate(CLASS_INFO) if c.malignant)

# Not a class: the label of a photo of which we only know that it doesn't show cancer. A model can
# learn from such a photo, but it can never give this answer.
NOT_CANCER = "not cancer"
LABEL_TO_INDEX: dict[str, int] = {**CODE_TO_INDEX, NOT_CANCER: NUM_CLASSES}

SPLIT_DIRS: tuple[str, ...] = ("Training", "Validation", "Testing")
IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})
