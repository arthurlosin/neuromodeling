"""Интерактивная ортографическая камера. OpenGL 3.3 или резервный QPainter."""

import math
import sys

import numpy as np
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QImage,
    QPainter,
    QPen,
    QPolygonF,
    QRadialGradient,
)
from PySide6.QtWidgets import QWidget


def rotation(yaw, tilt):
    a, b = math.radians(yaw), math.radians(tilt)
    c, s, j, k = math.cos(a), math.sin(a), math.cos(b), math.sin(b)
    return np.array([[c, -s, 0], [s * j, c * j, k], [-s * k, -c * k, j]], dtype="f4")


VERTEX = """
#version 330
uniform mat3 rot;
uniform vec2 scale;
uniform vec2 offset;
in vec3 pos;
in vec3 normal;
out vec3 n;
out vec3 edges;
void main(){
    vec3 p = rot * pos;
    gl_Position = vec4(p.xy * scale + offset, -p.z * 0.75, 1.0);
    n = rot * normal;
    edges = vec3(0.);
    edges[gl_VertexID%3] = 1.;
}
"""
FRAGMENT = """
#version 330
uniform bool wire;
uniform vec3 pigment;
in vec3 n;
in vec3 edges;
out vec4 frag;
void main(){
    vec3 N=normalize(n);
    if(!gl_FrontFacing) N=-N;
    vec3 V=vec3(0,0,1), L=normalize(vec3(-.46,.79,.52));
    float key=max(dot(N,L),0.);
    float fill=max(dot(N,normalize(vec3(.6,.2,.4))),0.);
    float rim=pow(1.-abs(N.z),3.);
    float spec=pow(max(dot(N,normalize(L+V)),0.),38.);
    float strip=pow(max(dot(N,normalize(vec3(.82,.3,.65))),0.),23.);
    vec3 color=pigment*(.34+.62*key+.28*fill+.075*N.y)
              +vec3(.65,.85,1.)*(.30*rim+.23*strip)+vec3(.42)*spec;
    if(wire){
        vec3 t=smoothstep(vec3(0.),fwidth(edges)*1.18,edges);
        color=mix(vec3(.04,.13,.20),color,.16+.84*min(min(t.x,t.y),t.z));
    }
    frag=vec4(color,1.);
}
"""


class GLRenderer:
    def __init__(self):
        import moderngl

        opts = {"backend": "egl"} if sys.platform.startswith("linux") else {}
        self.ctx = moderngl.create_standalone_context(require=330, **opts)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.program = self.ctx.program(vertex_shader=VERTEX, fragment_shader=FRAGMENT)
        self.vao = self.buffer = self.fb = None

    def upload(self, xyz, faces, normals):
        if self.vao:
            self.vao.release()
            self.buffer.release()
        values = np.column_stack((xyz, normals))[faces.ravel()].astype("f4")
        self.buffer = self.ctx.buffer(values.tobytes())
        self.vao = self.ctx.simple_vertex_array(self.program, self.buffer, "pos", "normal")

    def draw(self, w, h, rot, zoom, offset, wire, color):
        if self.fb is None or self.fb.size != (w, h):
            if self.fb:
                self.fb.release()
            self.fb = self.ctx.simple_framebuffer((w, h), components=4)
        self.fb.use()
        self.fb.clear(0, 0, 0, 0, depth=1.0)
        prg = self.program
        prg["rot"].write(rot.T.copy().tobytes())
        prg["scale"].value = (min(w, h) * zoom / w, min(w, h) * zoom / h)
        prg["offset"].value = offset
        prg["wire"].value = wire
        prg["pigment"].value = color
        self.vao.render()
        rgba = self.fb.read(components=4, alignment=1)
        return QImage(rgba, w, h, w * 4, QImage.Format_RGBA8888).mirrored(False, True)


def normalize(xyz):
    x = xyz - (xyz.min(0) + xyz.max(0)) / 2
    return x / max(np.linalg.norm(x, axis=1).max(), 1e-12)


def software_render(w, h, xyz, faces, rot, zoom, offset, wire, color):
    """Резервная растеризация без OpenGL для удалённых рабочих столов."""
    im = QImage(w, h, QImage.Format_ARGB32_Premultiplied)
    im.fill(Qt.transparent)
    p = QPainter(im)
    try:
        vertices = xyz @ rot.T
        tris = vertices[faces]
        normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-10)
        light = np.maximum(0.0, normals @ [-0.43, 0.76, 0.5])
        shade = np.clip((0.45 + light[:, None] * 0.64) * np.array(color) * 255, 0, 255).astype("uint8")
        polys = vertices[:, :2] * [1, -1] * min(w, h) * zoom / 2
        polys += [w * (1 + offset[0]) / 2, h * (1 - offset[1]) / 2]
        points = [QPointF(*v) for v in polys]
        for i in tris[:, :, 2].mean(1).argsort():
            a, b, c = faces[i]
            col = QColor(*map(int, shade[i]))
            p.setBrush(col)
            p.setPen(QPen(QColor("#15334b") if wire else col, 0.7))
            p.drawPolygon(QPolygonF([points[a], points[b], points[c]]))
    finally:
        p.end()
    return im


class Viewer(QWidget):
    backend = Signal(str)
    changed = Signal()

    def __init__(self):
        super().__init__()
        self.setMinimumSize(220, 200)
        self.gl = None
        self.cpu = False
        self.dark = True
        self.data = None
        self.wire = False
        self.start = None
        self.reset()
        self.setFocusPolicy(Qt.StrongFocus)
        self.setCursor(Qt.OpenHandCursor)

    def load(self, path):
        with np.load(path, allow_pickle=False) as d:
            self.data = (normalize(d["xyz"]), d["faces"], d["normals"])
        if not self.cpu:
            try:
                if not self.gl:
                    self.gl = GLRenderer()
                self.gl.upload(*self.data)
                self.backend.emit("OpenGL")
            except Exception:
                self.cpu = True
                self.backend.emit("CPU")
        self.reset()

    def clear(self):
        self.data = None
        self.reset()

    def refresh(self):
        self.frame = None
        self.update()
        self.changed.emit()

    def reset(self, yaw=-34.0, tilt=54.0):
        self.yaw, self.tilt = yaw, tilt
        self.zoom = 0.86
        self.offset = (0.0, 0.0)
        self.refresh()

    def toggle_wire(self, on):
        self.wire = on
        self.refresh()

    def magnify(self, factor):
        self.zoom = min(8.0, max(0.11, self.zoom * factor))
        self.refresh()

    def resizeEvent(self, event):
        self.frame = None

    def wheelEvent(self, event):
        self.magnify(1.13 ** (event.angleDelta().y() / 120))
        event.accept()

    def mouseDoubleClickEvent(self, event):
        self.reset()

    def mousePressEvent(self, event):
        self.start = event.position()
        self.setCursor(Qt.ClosedHandCursor)

    def mouseReleaseEvent(self, event):
        self.start = None
        self.setCursor(Qt.OpenHandCursor)
        self.refresh()

    def mouseMoveEvent(self, event):
        if self.start is None:
            return
        d = event.position() - self.start
        self.start = event.position()
        if event.buttons() & Qt.LeftButton and not event.modifiers() & Qt.ShiftModifier:
            self.yaw -= d.x() * 0.52
            self.tilt += d.y() * 0.52
        else:
            x, y = self.offset
            self.offset = (x + 2 * d.x() / self.width(), y - 2 * d.y() / self.height())
        self.refresh()

    def paintEvent(self, event):
        painter = QPainter(self)
        try:
            self.draw_scene(painter)
        finally:
            painter.end()

    def draw_scene(self, p):
        w, h = self.width(), self.height()
        grad = QRadialGradient(w * 0.48, h * 0.42, max(w, h) * 0.82)
        grad.setColorAt(0, QColor("#23364c" if self.dark else "#ffffff"))
        grad.setColorAt(1, QColor("#0f1723" if self.dark else "#e2eaf1"))
        p.fillRect(self.rect(), grad)
        p.setPen(QColor(138, 165, 196, 29 if self.dark else 52))
        for x in range(w // 2 % 24, w, 24):
            for y in range(h // 2 % 24, h, 24):
                p.drawPoint(x, y)
        if self.data is None:
            return
        rot = rotation(self.yaw, self.tilt)
        if self.frame is None:
            factor = min(2.0, 1900 / max(w, h)) if self.start is None else 1.0
            color = (0.35, 0.73, 0.91) if self.dark else (0.19, 0.54, 0.77)
            if not self.cpu:
                try:
                    self.frame = self.gl.draw(
                        int(w * factor), int(h * factor), rot, self.zoom, self.offset, self.wire, color
                    )
                except Exception:
                    self.cpu = True
                    self.backend.emit("CPU")
            if self.cpu:
                self.frame = software_render(
                    w, h, *self.data[:2], rot, self.zoom, self.offset, self.wire, color
                )
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        p.drawImage(self.rect(), self.frame)
        p.setRenderHint(QPainter.Antialiasing)
        origin = QPointF(49.0, h - 49.0)
        font = QFont(self.font())
        font.setPixelSize(11)
        font.setBold(True)
        p.setFont(font)
        for i, col in enumerate(["#f07172", "#20b99d", "#529cfa"]):
            delta = QPointF(float(rot[0, i]), float(-rot[1, i]))
            p.setPen(QPen(QColor(col), 2.0))
            p.drawLine(origin, origin + delta * 25)
            p.drawText(origin + 35 * delta + QPointF(-3.0, 4.0), "XYZ"[i])
