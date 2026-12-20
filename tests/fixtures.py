"""Искусственные пары для проверки кода, без претензии на физику деталей."""
import struct
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw




def ring(folder: Path, name: str, sides=48, hole=0.5, height=0.7, scale=(1, 1)):
    (folder / "STL").mkdir(parents=True, exist_ok=True)
    a = np.arange(sides) * (2 * np.pi / sides)
    xy = np.stack((np.cos(a), np.sin(a)), axis=1) * np.array(scale)
    loops = [np.column_stack((r * xy, np.full(sides, z)))
             for r, z in ((1, 0), (1, height), (hole, height), (hole, 0))]
    faces = []
    for i, u in enumerate(loops):
        v = loops[(i + 1) % 4]
        for j in range(sides):
            k = (j + 1) % sides
            faces += [(u[j], u[k], v[k]), (u[j], v[k], v[j])]
    with (folder / "STL" / f"{name}.StL").open("wb") as stream:
        stream.write(struct.pack("<80sI", b"synthetic", len(faces)))
        for p, q, r in faces:
            normal = np.cross(q - p, r - p)
            normal /= np.linalg.norm(normal)
            stream.write(struct.pack("<12fH", *normal, *p, *q, *r, 0))
    img = Image.new("RGB", (96, 80), "white")
    pen = ImageDraw.Draw(img)
    for radius, color in ((1, (70, 90, 110)), (hole, "white")):
        pen.polygon([tuple(p) for p in xy * 35 * radius + [48, 40]], fill=color)
    img.save(folder / f"{name}.JPG", quality=95)


def make_demo(data: Path, classes, n=5):
    for i, cls in enumerate(classes):
        for j in range(n):
            ring(data / cls, f"test.{j}", (3, 4, 5, 6, 24)[i % 5],
                 0.20 + 0.05 * j, 0.55 + 0.03 * i,
                 ((1, 1), (1, 0.52), (0.52, 1))[(i // 5) % 3])


def step_ring(path: Path, radius=10, hole=4, height=5):
    """Записать настоящий STEP-файл с цилиндрической сквозной полостью."""
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.IFSelect import IFSelect_RetDone
    path.parent.mkdir(parents=True, exist_ok=True)
    outer = BRepPrimAPI_MakeCylinder(radius, height).Shape()
    inner = BRepPrimAPI_MakeCylinder(hole, height).Shape()
    shape = BRepAlgoAPI_Cut(outer, inner).Shape()
    writer = STEPControl_Writer()
    assert writer.Transfer(shape, STEPControl_AsIs) == IFSelect_RetDone
    assert writer.Write(str(path)) == IFSelect_RetDone


def photo(path: Path, hole=4, scale=1):
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (64, 64), "white")
    pen = ImageDraw.Draw(img)
    for radius, color in ((25, "navy"), (hole * 2.5, "white")):
        pen.ellipse((32 - radius, 32 - radius * scale, 32 + radius, 32 + radius * scale),
                    fill=color)
    img.save(path)
