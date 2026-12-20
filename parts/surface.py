"""Геометрия окна просмотра и экспорт триангулированной поверхности."""

import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
from vtkmodules.util.numpy_support import vtk_to_numpy
from vtkmodules.vtkFiltersCore import vtkPolyDataNormals, vtkQuadricDecimation
from vtkmodules.vtkIOGeometry import vtkSTLWriter

from .geometry import edge_count, read_mesh


def arrays(poly):
    points = vtk_to_numpy(poly.GetPoints().GetData())
    cells = vtk_to_numpy(poly.GetPolys().GetConnectivityArray()).reshape(-1, 3)
    if not np.isfinite(points).all() or not cells.size or np.ptp(points, axis=0).max() <= 0:
        raise ValueError("Поверхность пуста или содержит некорректные координаты")
    return points, cells


def scene(source, folder):
    """Визуализация работает с копией, исходная сетка сохраняется целиком."""
    source, folder = Path(source), Path(folder)
    path = folder / "surface.stl"
    if source.suffix.lower() == ".stl":
        if source.resolve() != path.resolve():
            shutil.copyfile(source, path)
        poly = read_mesh(path)
    elif source.suffix.lower() in {".stp", ".step"}:
        from .step import read_step

        poly = read_step(source, 128)
        writer = vtkSTLWriter()
        writer.SetInputData(poly)
        writer.SetFileTypeToBinary()
        writer.SetFileName(str(path))
        if not writer.Write():
            raise OSError("Ошибка сохранения временной сетки")
    else:
        raise ValueError("Поддерживаются только STL, STP и STEP")
    points, cells = arrays(poly)
    info = dict(
        triangles=len(cells), extent=np.ptp(points, axis=0).tolist(), problem_edges=edge_count(poly)
    )
    if len(cells) > 320000:
        dec = vtkQuadricDecimation()
        dec.SetInputData(poly)
        dec.SetTargetReduction(1 - 320000 / len(cells))
        dec.Update()
        poly = dec.GetOutput()
    normals = vtkPolyDataNormals()
    normals.SetInputData(poly)
    normals.SetFeatureAngle(52)
    normals.ConsistencyOn()
    normals.SplittingOn()
    normals.ComputePointNormalsOn()
    normals.Update()
    mesh = normals.GetOutput()
    xyz, faces = arrays(mesh)
    normal = vtk_to_numpy(mesh.GetPointData().GetNormals())
    np.savez(
        folder / "view.npz", xyz=xyz.astype("f4"), faces=faces.astype("i4"), normals=normal.astype("f4")
    )
    return info


def export(source, dest):
    """Сначала пишем во временный файл, чтобы не испортить прошлый экспорт."""
    source, dest = Path(source), Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=dest.parent, suffix=dest.suffix)
    os.close(fd)
    try:
        if dest.suffix.lower() == ".stl":
            shutil.copyfile(source, temp)
        elif dest.suffix.lower() in {".stp", ".step"}:
            write_step(source, Path(temp))
        else:
            raise ValueError("Требуется расширение STL или STEP")
        os.replace(temp, dest)
    finally:
        Path(temp).unlink(missing_ok=True)


def write_step(source, target):
    """Open CASCADE создаёт плоские грани STL и сшивает их в оболочки."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Sewing
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.Interface import Interface_Static
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
    from OCP.StlAPI import StlAPI_Reader
    from OCP.TopoDS import TopoDS_Shape

    shape = TopoDS_Shape()
    if not StlAPI_Reader().Read(shape, str(source)) or shape.IsNull():
        raise ValueError("Не удалось построить грани из STL")
    sewing = BRepBuilderAPI_Sewing(1.0e-7)
    sewing.Add(shape)
    sewing.Perform()
    shell = sewing.SewedShape()
    if shell.IsNull():
        raise ValueError("Не удалось сшить поверхность STEP")
    writer = STEPControl_Writer()
    # Для треугольных плоских граней достаточно кривых в пространстве.
    Interface_Static.SetIVal_s("write.surfacecurve.mode", 0)
    if writer.Transfer(shell, STEPControl_AsIs) != IFSelect_RetDone:
        raise ValueError("Не удалось создать представление STEP")
    if writer.Write(str(target)) != IFSelect_RetDone:
        raise OSError("Не удалось записать STEP")
