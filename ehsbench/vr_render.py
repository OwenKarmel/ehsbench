"""Off-screen operator views of the live Isaac USD stage, isolated from Kit.

Only the graphics process imports OpenGL. Geometry is uploaded once. Each
update supplies the poses for all four views and one shared shadow map.
"""

from __future__ import annotations

import ctypes
import math

import numpy as np
from scipy.spatial.transform import Rotation

from . import rig


def transforms(rows):
    """Convert [x, y, z, qw, qx, qy, qz] rows into homogeneous transforms."""
    rows = np.atleast_2d(np.asarray(rows, dtype=float))
    out = np.tile(np.eye(4), (len(rows), 1, 1))
    out[:, :3, :3] = Rotation.from_quat(rows[:, [4, 5, 6, 3]]).as_matrix()
    out[:, :3, 3] = rows[:, :3]
    return out


def projection():
    width, height = rig.C270_RESOLUTION
    scale = 1.0 / math.tan(math.radians(rig.C270_VFOV_DEG) / 2)
    near, far = 0.01, 10.0  # Match arena.embodiment.pinhole.
    return np.array([[scale * height / width, 0, 0, 0], [0, scale, 0, 0],
                     [0, 0, -(far + near) / (far - near), -2 * near * far / (far - near)],
                     [0, 0, -1, 0]])


def looking_at(eye, target):
    pose = np.eye(4)
    pose[:3, :3] = rig.look_at_matrix(eye, target)
    pose[:3, 3] = eye
    return pose


def camera_poses(poses, wrist, origin, names):
    """Return camera-to-world matrices in the rig's OpenGL convention."""
    result = {}
    for cam in rig.FIXED_CAMERAS:
        if cam.name in names:
            result[cam.name] = looking_at(np.add(origin, cam.pos), np.add(origin, cam.look_at))
    for cam in rig.WRIST_CAMERAS:
        if cam.name in names:
            body = f"{cam.arm}_arm/{wrist['parent']}"
            mount = transforms([*wrist["pos"], *wrist["quat_wxyz"]])[0]
            result[cam.name] = transforms(poses[body])[0] @ mount
    return {name: result[name] for name in names}


def _geometry(meshes, geoms, bodies, boxes=None):
    """Pack opaque then translucent triangles, optionally retaining opaque mesh bounds."""
    vertices, indices, textures = [], [], []
    offset = 0
    counts = []
    for opaque in (True, False):
        count = 0
        for geom in geoms:
            rgba = geom["rgba"]
            if (rgba[3] >= 0.999) != opaque:
                continue
            v, faces = meshes[geom["mesh"]]
            pose = transforms([*geom["pos"], *geom["quat"]])[0]
            p = np.asarray(v, np.float32) @ pose[:3, :3].T + pose[:3, 3]
            # Area-weighted normals. The fragment shader also uses the true
            # triangle plane at sharp creases, e.g. the edges of gripper pads.
            a, b, c = p[faces].transpose(1, 0, 2)
            face = np.cross(b - a, c - a)
            normal = np.stack([np.bincount(faces.ravel(), np.repeat(x, 3), minlength=len(v))
                               for x in face.T], axis=1)
            normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-16)
            item = np.empty((len(v), 14), np.float32)
            item[:, :3], item[:, 3:6], item[:, 6:10] = p, normal, rgba
            item[:, 10] = 0 if geom["body"] is None else bodies.index(geom["body"]) + 1
            if opaque and boxes is not None and faces.size:
                boxes.append((int(item[0, 10]), count, faces.size, p.min(axis=0), p.max(axis=0)))
            item[:, 11:] = -1
            if "texture" in geom:
                path, uv = geom["texture"]
                if path not in textures:
                    textures.append(path)
                item[:, 11:13] = uv
                item[:, 13] = textures.index(path)
            vertices.append(item)
            indices.append(np.asarray(faces + offset, np.uint32).ravel())
            offset += len(v)
            count += faces.size
        counts.append(count)
    if not offset:
        raise ValueError("No visible stage geometry for the VR cameras")
    return np.concatenate(vertices), np.concatenate(indices), counts, textures


_VERTEX = """#version 430
layout(location=0) in vec3 position;
layout(location=1) in vec3 normal;
layout(location=2) in vec4 rgba;
layout(location=3) in float body;
layout(location=4) in vec3 uvLayer;
out vec3 st;
uniform mat4 poses[64];
uniform mat4 vp;
out vec3 world;
out vec3 n;
out vec4 base;
void main() {
    mat4 model = poses[int(body)];
    vec4 point = model * vec4(position, 1);
    gl_Position = vp * point;
    world = point.xyz;
    n = mat3(model) * normal;
    base = rgba;
    st = uvLayer;
}
"""
_FRAGMENT = """#version 430
in vec3 world;
in vec3 n;
in vec4 base;
in vec3 st;
layout(binding=1) uniform sampler2DArray diffuse;
uniform vec3 eye;
uniform vec3 light;
uniform mat4 fromLight;
uniform sampler2DShadow shadow;
layout(location=0) out vec4 color;

float visibility(vec3 p, float cosine) {
    vec3 st = (fromLight * vec4(p, 1)).xyz * 0.5 + 0.5;
    if (any(lessThan(st,vec3(0))) || any(greaterThan(st,vec3(1)))) return 1.0;
    st.z -= 0.00018 + 0.00042 * (1.0 - cosine);
    vec2 texel = 1.2 / vec2(textureSize(shadow, 0));
    float total = 0;
    for (int y = -1; y <= 1; ++y)
        for (int x = -1; x <= 1; ++x)
            total += texture(shadow, st + vec3(vec2(x,y) * texel, 0));
    return total / 9.0;
}

void main() {
    vec3 plane = normalize(cross(dFdx(world), dFdy(world)));
    vec3 normal = normalize(n);
    if (dot(normal, plane) < 0) normal = -normal;
    if (!(dot(normal, plane) > 0.82)) normal = plane;
    vec3 view = normalize(eye - world);
    vec3 lightDir = normalize(light - world);
    float nl = max(dot(normal, lightDir), 0);
    float sun = visibility(world, nl);
    vec3 windowDir = normalize(vec3(0.9, -0.52, 0.7));
    float fill = max(dot(normal, windowDir), 0);
    float sky = 0.5 + 0.5 * normal.z;
    vec3 ambient = mix(vec3(0.28,0.245,0.215), vec3(0.38,0.42,0.49), sky);
    vec3 illum = ambient + vec3(0.79,0.74,0.65) * (nl * sun)
                         + vec3(0.17,0.20,0.25) * fill;
    float rim = pow(1.0 - clamp(dot(normal, view), 0, 1), 4.0);
    float highlight = pow(max(dot(normal, normalize(view + lightDir)), 0), 52.0) * sun;
    float edge = pow(max(dot(normal, normalize(view + windowDir)), 0), 24.0);
    bool clear = base.a < 0.999;
    vec3 albedo = pow(base.rgb, vec3(2.2));
    if (st.z >= 0.0) {
        // The reverse side of the tape has its own unprinted backing.
        if (!gl_FrontFacing) discard;
        albedo = texture(diffuse, st).rgb;
    }
    vec3 rgb = albedo * illum;
    rgb += (clear ? 0.75 : 0.12) * vec3(highlight + 0.42 * edge + 0.4 * rim);
    float alpha = clear ? min(1.0, base.a + rim * 0.5 + highlight * 0.45) : 1.0;
    // Preserve detail on the white tabletop and the dark gripper pads.
    rgb = (rgb * 0.74 + 0.003 * sky) / (1.0 + 0.57 * rgb);
    color = vec4(pow(max(rgb, vec3(0)), vec3(1.0 / 2.2)), alpha);
}
"""


class OpaqueMeshes:
    """Conservative visibility test for the camera pass.

    Geometry outside a wrist view can still cast shadows. Keep the complete
    shadow pass and preserve the original triangle order for all views.
    """

    def __init__(self, boxes):
        self.bodies, first, counts, lower, upper = map(np.asarray, zip(*boxes, strict=True))
        center = (upper + lower) * .5
        self.sizes = (upper - lower) * .5
        self.centers = np.c_[center, np.ones(len(boxes))]
        self.first = (first * 4).astype(np.uintp)
        self.counts = counts.astype(np.int32)

    def select(self, matrices, views):
        clip = (views[:, None] @ matrices[None, :])[:, self.bodies]
        # Six inward-facing planes in each object's local coordinates.
        w, xyz = clip[..., 3:4, :], clip[..., :3, :]
        planes = np.concatenate((w + xyz, w - xyz), axis=2)
        # Maximum signed value over the box. Reject only if every corner
        # lies outside one plane, allowing for float32 vertex arithmetic.
        extent = np.einsum("cnij,nj->cni", planes, self.centers)
        extent += np.einsum("cnij,nj->cni", np.abs(planes[..., :3]), self.sizes)
        return (extent >= -1e-4).all(axis=-1)

    def draw(self, gl, mask):
        offsets = self.first[mask]
        counts = self.counts[mask]
        if len(counts):
            gl.glMultiDrawElements(gl.GL_TRIANGLES, counts, gl.GL_UNSIGNED_INT,
                                   offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_void_p)), len(counts))


class StageRenderer:
    """One EGL context, one draw per material pass and a single readback per batch."""

    def __init__(self, meshes, geoms, bodies, wrist, origin, names, quality, samples=4):
        from mujoco.egl import GLContext
        from OpenGL import GL as gl
        from OpenGL.GL.shaders import compileProgram, compileShader

        if len(bodies) >= 64:
            raise ValueError("The stage renderer supports at most 63 moving bodies")
        self.bodies = list(bodies)
        self.names, self.wrist, self.origin = tuple(names), wrist, origin
        from .vr_cameras import CameraEncoder

        self.encoder = CameraEncoder(quality)
        self.width, self.height = rig.C270_RESOLUTION
        self.columns = min(len(names), 2)
        self.size = (self.width * self.columns, self.height * math.ceil(len(names) / self.columns))
        self._pixels = np.empty((self.size[1], self.size[0], 4), dtype=np.uint8)
        self.context = GLContext(*self.size)
        self.context.make_current()
        self.gl = gl
        self.device = gl.glGetString(gl.GL_RENDERER).decode()
        self.shadow_size = 1536
        self.light = np.add(rig.room_to_table(rig.ROOM_CEILING_LIGHT_R), origin)
        target = np.add(origin, (0.28, 0, 0.04))
        light_view = np.linalg.inv(looking_at(self.light, target))
        # Orthographic light covering the workspace and both arms.
        ortho = np.diag([1 / 0.91, 1 / 0.91, -0.5, 1])
        ortho[2, 3] = -1
        self.light_vp = ortho @ light_view

        self.lit = compileProgram(compileShader(_VERTEX, gl.GL_VERTEX_SHADER),
                                  compileShader(_FRAGMENT, gl.GL_FRAGMENT_SHADER))
        self.depth = compileProgram(compileShader(_VERTEX, gl.GL_VERTEX_SHADER),
                                    compileShader("#version 430\nvoid main() {}", gl.GL_FRAGMENT_SHADER))
        self.uniform = {(program, name): gl.glGetUniformLocation(program, name)
                        for program in (self.lit, self.depth)
                        for name in ("vp", "poses", "eye", "light", "fromLight", "shadow")}
        boxes = []
        v, i, self.counts, textures = _geometry(meshes, geoms, self.bodies, boxes)
        self.culling = OpaqueMeshes(boxes) if boxes else None
        self._upload_textures(textures)
        gl.glBindVertexArray(gl.glGenVertexArrays(1))
        for target, data in ((gl.GL_ARRAY_BUFFER, v), (gl.GL_ELEMENT_ARRAY_BUFFER, i)):
            gl.glBindBuffer(target, gl.glGenBuffers(1))
            gl.glBufferData(target, data.nbytes, data, gl.GL_STATIC_DRAW)
        for index, (size, start) in enumerate(((3, 0), (3, 3), (4, 6), (1, 10), (3, 11))):
            gl.glEnableVertexAttribArray(index)
            gl.glVertexAttribPointer(index, size, gl.GL_FLOAT, gl.GL_FALSE, v.strides[0], ctypes.c_void_p(start * 4))
        self._buffers(samples)
        gl.glEnable(gl.GL_DEPTH_TEST)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
        gl.glClearColor(0.7, 0.76, 0.82, 1.0)

    def _upload_textures(self, paths):
        from PIL import Image

        gl = self.gl
        target = gl.GL_TEXTURE_2D_ARRAY
        gl.glActiveTexture(gl.GL_TEXTURE1)
        gl.glBindTexture(target, gl.glGenTextures(1))
        images = []
        for path in paths:
            with Image.open(path) as image:
                image = image.convert("RGBA")
                image.thumbnail((2048, 2048))
                images.append(image.transpose(Image.Transpose.FLIP_TOP_BOTTOM))
        # Supply a complete sampler even on untextured stages.
        if not images:
            images.append(Image.new("RGBA", (1, 1), "white"))
        width = max(image.width for image in images)
        height = max(image.height for image in images)
        layers = np.stack([np.asarray(im.resize((width, height))) for im in images])
        gl.glTexImage3D(target, 0, gl.GL_SRGB8_ALPHA8, width, height, len(images), 0,
                        gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, layers)
        gl.glGenerateMipmap(target)
        gl.glTexParameteri(target, gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR_MIPMAP_LINEAR)
        gl.glTexParameteri(target, gl.GL_TEXTURE_WRAP_S, gl.GL_CLAMP_TO_EDGE)
        gl.glTexParameteri(target, gl.GL_TEXTURE_WRAP_T, gl.GL_CLAMP_TO_EDGE)
        gl.glActiveTexture(gl.GL_TEXTURE0)

    def _buffers(self, samples):
        gl = self.gl

        def framebuffer():
            index = gl.glGenFramebuffers(1)
            gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, index)
            return index

        def renderbuffer(attachment, kind, n):
            gl.glBindRenderbuffer(gl.GL_RENDERBUFFER, gl.glGenRenderbuffers(1))
            gl.glRenderbufferStorageMultisample(gl.GL_RENDERBUFFER, n, kind, *self.size)
            gl.glFramebufferRenderbuffer(gl.GL_FRAMEBUFFER, attachment, gl.GL_RENDERBUFFER,
                                         gl.glGetIntegerv(gl.GL_RENDERBUFFER_BINDING))

        def check():
            status = gl.glCheckFramebufferStatus(gl.GL_FRAMEBUFFER)
            if status != gl.GL_FRAMEBUFFER_COMPLETE:
                raise RuntimeError(f"Incomplete camera framebuffer {status}")

        self.multisample = framebuffer()
        renderbuffer(gl.GL_COLOR_ATTACHMENT0, gl.GL_RGBA8, samples)
        renderbuffer(gl.GL_DEPTH_ATTACHMENT, gl.GL_DEPTH_COMPONENT24, samples)
        check()
        self.resolved = framebuffer()
        renderbuffer(gl.GL_COLOR_ATTACHMENT0, gl.GL_RGBA8, 0)
        check()
        self.shadows = framebuffer()
        tex = gl.glGenTextures(1)
        gl.glBindTexture(gl.GL_TEXTURE_2D, tex)
        gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_DEPTH_COMPONENT24, self.shadow_size, self.shadow_size,
                        0, gl.GL_DEPTH_COMPONENT, gl.GL_FLOAT, None)
        for key, val in ((gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR), (gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR),
                         (gl.GL_TEXTURE_COMPARE_MODE, gl.GL_COMPARE_REF_TO_TEXTURE),
                         (gl.GL_TEXTURE_COMPARE_FUNC, gl.GL_LEQUAL), (gl.GL_TEXTURE_WRAP_S, gl.GL_CLAMP_TO_EDGE),
                         (gl.GL_TEXTURE_WRAP_T, gl.GL_CLAMP_TO_EDGE)):
            gl.glTexParameteri(gl.GL_TEXTURE_2D, key, val)
        gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_DEPTH_ATTACHMENT, gl.GL_TEXTURE_2D, tex, 0)
        gl.glDrawBuffer(gl.GL_NONE)
        gl.glReadBuffer(gl.GL_NONE)
        check()

    def draw(self, poses):
        gl = self.gl
        loc = self.uniform
        matrices = transforms([[0, 0, 0, 1, 0, 0, 0], *(poses[name] for name in self.bodies)])
        cameras = camera_poses(poses, self.wrist, self.origin, self.names)
        opaque, clear = self.counts
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.shadows)
        gl.glViewport(0, 0, self.shadow_size, self.shadow_size)
        gl.glClear(gl.GL_DEPTH_BUFFER_BIT)
        gl.glUseProgram(self.depth)
        gl.glUniformMatrix4fv(loc[self.depth, "vp"], 1, True, self.light_vp)
        gl.glUniformMatrix4fv(loc[self.depth, "poses"], len(matrices), True, matrices)
        gl.glEnable(gl.GL_POLYGON_OFFSET_FILL)
        gl.glPolygonOffset(2.0, 3.0)
        gl.glDrawElements(gl.GL_TRIANGLES, opaque, gl.GL_UNSIGNED_INT, None)
        gl.glDisable(gl.GL_POLYGON_OFFSET_FILL)
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.multisample)
        gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)
        gl.glUseProgram(self.lit)
        gl.glUniformMatrix4fv(loc[self.lit, "fromLight"], 1, True, self.light_vp)
        gl.glUniformMatrix4fv(loc[self.lit, "poses"], len(matrices), True, matrices)
        gl.glUniform3fv(loc[self.lit, "light"], 1, self.light)
        gl.glUniform1i(loc[self.lit, "shadow"], 0)
        width, height = self.width, self.height
        tiles = {}
        vp = projection() @ np.linalg.inv(np.stack(tuple(cameras.values())))
        if self.culling:
            visible = self.culling.select(matrices, vp)
        for i, (name, camera) in enumerate(cameras.items()):
            x, y = i % self.columns * width, i // self.columns * height
            gl.glViewport(x, y, width, height)
            tiles[name] = (x, self.size[1] - y - height, x + width, self.size[1] - y)
            gl.glUniformMatrix4fv(loc[self.lit, "vp"], 1, True, vp[i])
            gl.glUniform3fv(loc[self.lit, "eye"], 1, camera[:3, 3])
            if self.culling:
                self.culling.draw(gl, visible[i])
            if clear:
                gl.glEnable(gl.GL_BLEND)
                gl.glEnable(gl.GL_CULL_FACE)
                gl.glDepthMask(False)
                gl.glDrawElements(gl.GL_TRIANGLES, clear, gl.GL_UNSIGNED_INT, ctypes.c_void_p(opaque * 4))
                gl.glDepthMask(True)
                gl.glDisable(gl.GL_CULL_FACE)
                gl.glDisable(gl.GL_BLEND)

        gl.glBindFramebuffer(gl.GL_DRAW_FRAMEBUFFER, self.resolved)
        # Flip the atlas during multisample resolve. Each JPEG tile now
        # has positive row stride and can be passed directly to OpenCV.
        gl.glBlitFramebuffer(0, 0, *self.size, 0, self.size[1], self.size[0], 0,
                             gl.GL_COLOR_BUFFER_BIT, gl.GL_NEAREST)
        gl.glBindFramebuffer(gl.GL_READ_FRAMEBUFFER, self.resolved)
        gl.glReadPixels(0, 0, *self.size, gl.GL_BGRA, gl.GL_UNSIGNED_BYTE, self._pixels)
        images = {name: self._pixels[y:bottom, x:right] for name, (x, y, right, bottom) in tiles.items()}
        return self.encoder(images, bgra=True)

    def close(self):
        self.encoder.close()
        self.context.free()
