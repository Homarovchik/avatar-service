import numpy as np
from PIL import Image
from insightface.utils import face_align


class FaceNotFoundError(ValueError):
    """Лицо не найдено"""


def _bgr(image: Image.Image) -> np.ndarray:
    rgb = np.array(image.convert("RGB"), dtype=np.uint8)
    return np.ascontiguousarray(rgb[:, :, ::-1])


def detect_face(face_app, image: Image.Image):
    arr = _bgr(image)
    faces = face_app.get(arr)
    if not faces:
        raise FaceNotFoundError("No face detected in the input image")
    return max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))


def face_embedding(face_app, image: Image.Image) -> np.ndarray:
    """L2-нормированный ArcFace-эмбеддинг (512 мер)."""
    return detect_face(face_app, image).normed_embedding


def aligned_crop(image: Image.Image, face, size: int = 112) -> np.ndarray:
    """Выровненный кроп по ключевым точкам для IP-Adapter PlusV2."""
    return face_align.norm_crop(_bgr(image), landmark=face.kps, image_size=size)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))