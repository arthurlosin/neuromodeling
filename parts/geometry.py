"""STEP / STL ↔ воксели. В VTK координаты XYZ, у NumPy и PyTorch оси объёма ZYX."""
import os
import tempfile
from pathlib import Path

import numpy as np
from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy
from vtkmodules.vtkCommonDataModel import vtkImageData
from vtkmodules.vtkFiltersCore import (
    vtkCleanPolyData, vtkFeatureEdges, vtkFlyingEdges3D, vtkTriangleFilter,
)
from vtkmodules.vtkImagingStencil import vtkImageStencilToImage, vtkPolyDataToImageStencil
from vtkmodules.vtkIOGeometry import vtkSTLReader, vtkSTLWriter


def read_mesh(path: Path):
    reader = vtkSTLReader()
    reader.SetFileName(str(path))
    reader.MergingOn()
    reader.Update()
    poly = reader.GetOutput()
    if reader.GetErrorCode() or poly.GetNumberOfPolys() < 4:
        raise ValueError("STL пуст, повреждён или содержит слишком мало треугольников")
    return poly


def edge_count(poly, *, boundary=True, nonmanifold=True):
    edges = vtkFeatureEdges()
    edges.SetInputData(poly)
    edges.SetBoundaryEdges(boundary)
    edges.SetNonManifoldEdges(nonmanifold)
    edges.FeatureEdgesOff()
    edges.ManifoldEdgesOff()
    edges.Update()
    return edges.GetOutput().GetNumberOfCells()


def voxelize(path: Path, grid: int, allow_open=False):
    if path.suffix.casefold() in {".stp", ".step"}:
        from .step import read_step
        poly = read_step(path, grid)
    else:
        poly = read_mesh(path)
    xyz = vtk_to_numpy(poly.GetPoints().GetData()).astype(np.float64)
    lo, hi = xyz.min(0), xyz.max(0)
    spans = hi - lo
    if not np.isfinite(spans).all() or np.any(spans <= 0):
        raise ValueError("некорректные размеры сетки")
    messages = []
    boundary = edge_count(poly, nonmanifold=False)
    if boundary:
        reason = f"открытые рёбра на поверхности ({boundary})"
        if not allow_open:
            raise ValueError(reason + ", проверьте геометрию или задайте allow_open=True")
        messages.append(reason)
    if edge_count(poly, boundary=False):
        messages.append("есть рёбра, общие для трёх и более граней")

    # Изотропное масштабирование. Центральный воксель попадает в центр
    # габаритного параллелепипеда даже для очень тонкой прокладки.
    scale = (grid - 5) / spans.max()
    xyz = (xyz - (lo + hi) / 2) * scale + grid // 2
    poly.GetPoints().SetData(numpy_to_vtk(np.ascontiguousarray(xyz), deep=True))
    poly.Modified()
    if spans.min() * scale < 2:
        messages.append("наименьший габарит меньше двух вокселей")

    stencil = vtkPolyDataToImageStencil()
    stencil.SetInputData(poly)
    stencil.SetOutputOrigin(0, 0, 0)
    stencil.SetOutputSpacing(1, 1, 1)
    stencil.SetOutputWholeExtent(0, grid - 1, 0, grid - 1, 0, grid - 1)
    image = vtkImageStencilToImage()
    image.SetInputConnection(stencil.GetOutputPort())
    image.SetInsideValue(1)
    image.SetOutsideValue(0)
    image.SetOutputScalarTypeToUnsignedChar()
    image.Update()
    a = vtk_to_numpy(image.GetOutput().GetPointData().GetScalars())
    vox = a.reshape(grid, grid, grid).copy()
    if not vox.any():
        raise ValueError("пустой объём, проверьте модель или увеличьте grid")
    if any(vox.take([0, -1], axis=i).any() for i in range(3)):
        raise ValueError("некорректная заливка объёма выходит на границу сетки")
    return vox, spans.tolist(), messages


def export_stl(prob: np.ndarray, path: Path, threshold: float, size: float = 1.0):
    """Построить поверхность по вероятностям, отцентрировать и задать габарит."""
    if path.suffix.lower() != ".stl":
        raise ValueError("файл результата должен иметь расширение .stl")
    if not (np.isfinite(size) and size > 0 and 0 < threshold < 1):
        raise ValueError("нужны положительный габарит и порог строго между 0 и 1")
    if prob.ndim != 3 or not np.isfinite(prob).all():
        raise ValueError("сеть вернула некорректную карту вероятностей")
    if prob.max() <= threshold:
        raise ValueError(f"пустая поверхность, максимум {prob.max():.4f}, порог "
                         f"{threshold:.4f}. Проверьте класс и качество обучения "
                         "или задайте меньший threshold")
    field = np.pad(prob.astype(np.float32), 1)
    data = vtkImageData()
    data.SetDimensions(*field.shape[::-1])
    data.GetPointData().SetScalars(numpy_to_vtk(field.ravel(), deep=True))
    surface = vtkFlyingEdges3D()
    surface.SetInputData(data)
    surface.SetValue(0, threshold)
    surface.ComputeNormalsOff()
    clean = vtkCleanPolyData()
    clean.SetInputConnection(surface.GetOutputPort())
    tri = vtkTriangleFilter()
    tri.SetInputConnection(clean.GetOutputPort())
    tri.PassLinesOff()
    tri.PassVertsOff()
    tri.Update()
    mesh = tri.GetOutput()
    if not mesh.GetNumberOfPolys():
        raise ValueError("не удалось построить треугольники")
    xyz = vtk_to_numpy(mesh.GetPoints().GetData())
    lo, hi = xyz.min(0), xyz.max(0)
    xyz[:] = (xyz - (lo + hi) / 2) * (size / (hi - lo).max())
    mesh.GetPoints().Modified()
    mesh.Modified()
    if not np.isfinite(xyz).all() or np.ptp(xyz, axis=0).min() <= 0:
        raise ValueError("неверный масштаб результата")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=path.parent, suffix=".stl")
    os.close(fd)
    try:
        writer = vtkSTLWriter()
        writer.SetInputData(mesh)
        writer.SetFileName(temp)
        writer.SetFileTypeToBinary()
        writer.Write()
        if writer.GetErrorCode() or os.path.getsize(temp) <= 84:
            raise OSError(f"ошибка записи {path}")
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)
    return {"triangles": mesh.GetNumberOfPolys(),
            "extent_xyz": np.ptp(xyz, axis=0).tolist(),
            "problem_edges": edge_count(mesh)}
