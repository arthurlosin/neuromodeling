"""Чтение геометрии STEP из файла .stp или .step с помощью Open CASCADE."""
from pathlib import Path
from tempfile import TemporaryDirectory

from .geometry import read_mesh


def read_step(path: Path, grid: int):
    # Импорт по запросу. Режимам STL и классификации Open CASCADE не нужен.
    try:
        from OCP.Bnd import Bnd_Box
        from OCP.BRepBndLib import BRepBndLib
        from OCP.BRepMesh import BRepMesh_IncrementalMesh
        from OCP.IFSelect import IFSelect_RetDone
        from OCP.STEPControl import STEPControl_Reader
        from OCP.StlAPI import StlAPI_Writer
    except ImportError as exc:
        raise ImportError("Для STEP нужен cadquery-ocp. Выполните "
                          "python -m pip install -r requirements.txt") from exc

    try:
        reader = STEPControl_Reader()
        if reader.ReadFile(str(path)) != IFSelect_RetDone or reader.TransferRoots() < 1:
            raise ValueError("не удалось прочитать STEP или извлечь форму")
        shape = reader.OneShape()
        if shape.IsNull():
            raise ValueError("пустая геометрия STEP")
        bounds = Bnd_Box()
        BRepBndLib.Add_s(shape, bounds, False)
        if bounds.IsVoid() or bounds.IsOpen():
            raise ValueError("неограниченная или пустая геометрия STEP")
        x0, y0, z0, x1, y1, z1 = bounds.Get()
        # Допуск триангуляции задаём как долю размера вокселя.
        tolerance = max(1e-7, max(x1 - x0, y1 - y0, z1 - z0) / (grid * 6))
        mesh = BRepMesh_IncrementalMesh(shape, tolerance, False, 0.20, False)
        if not mesh.IsDone():
            raise ValueError("ошибка триангуляции STEP")
        # Промежуточная сетка строится только из выбранного STEP. Входной
        # каталог STL не открывается. Временный файл удаляется после чтения.
        with TemporaryDirectory() as tmp:
            temp = Path(tmp) / "surface.stl"
            writer = StlAPI_Writer()
            writer.ASCIIMode = False
            if not writer.Write(shape, str(temp)):
                raise ValueError("не удалось извлечь поверхность STEP")
            return read_mesh(temp)
    except (ValueError, OSError):
        raise
    except Exception as exc:
        raise ValueError(f"Ошибка Open CASCADE для {path.name}: {exc}") from exc
