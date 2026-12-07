import sys
from PIL import Image, ImageOps

from app.generation.loader import get_models
from app.generation.face import face_embedding, cosine_similarity, FaceNotFoundError

m = get_models()
a = Image.open(sys.argv[1])
b = Image.open(sys.argv[2])

ea, eb = face_embedding(m.face_app, a), face_embedding(m.face_app, b)
print(f"different persons cosine: {cosine_similarity(ea, eb):.3f}   (ожидаем < 0.3)")
print(f"same person (mirror)    : {cosine_similarity(ea, face_embedding(m.face_app, ImageOps.mirror(a))):.3f}   (ожидаем > 0.5)")

try:
    face_embedding(m.face_app, Image.open(sys.argv[3]))
    print("anime: face detected (неожиданно, но бывает)")
except FaceNotFoundError as e:
    print(f"anime: {e}  <- ветка ошибок работает")