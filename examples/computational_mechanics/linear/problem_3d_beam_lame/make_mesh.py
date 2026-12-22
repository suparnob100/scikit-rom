"""Write beam.msh: the clamped beam (0, 0.2) x (0, 3) x (0, 0.2) in linear tetrahedra, with named face tags.

    python make_mesh.py [h]          # h = target element size, default 0.05

Faces (surface tags): clamped 1 (y = 0), tip 2 (y = 3), left 3 (x = 0), right 4 (x = 0.2),
bottom 5 (z = 0), top 6 (z = 0.2). Volume tag: beam 11.
Needs gmsh (pip install gmsh).
"""
import sys
from pathlib import Path

import gmsh

LX, LY, LZ = 0.2, 3.0, 0.2
TOL = 1e-6          # gmsh pads OCC bounding boxes by about 1e-7


def build(h=0.05, out=Path(__file__).with_name("beam.msh")):
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("beam")
    vol = gmsh.model.occ.addBox(0, 0, 0, LX, LY, LZ)
    gmsh.model.occ.synchronize()

    faces = {"clamped": (1, 0.0), "tip": (1, LY), "left": (0, 0.0), "right": (0, LX),
             "bottom": (2, 0.0), "top": (2, LZ)}
    for k, (name, (axis, at)) in enumerate(faces.items(), start=1):
        ids = []
        for _, t in gmsh.model.getEntities(2):
            b = gmsh.model.getBoundingBox(2, t)
            if abs(b[axis] - at) < TOL and abs(b[axis + 3] - at) < TOL:
                ids.append(t)
        gmsh.model.addPhysicalGroup(2, ids, k, name)
    gmsh.model.addPhysicalGroup(3, [vol], 11, "beam")

    gmsh.option.setNumber("Mesh.MeshSizeMax", h)
    gmsh.option.setNumber("Mesh.MeshSizeMin", h)
    gmsh.model.mesh.generate(3)
    gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
    gmsh.write(str(out))
    gmsh.finalize()
    return out


if __name__ == "__main__":
    print(build(float(sys.argv[1]) if len(sys.argv) > 1 else 0.05))
