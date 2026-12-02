"""Write device.msh: the reference square (d = 0) split into the four subdomains, with named tags.

    python make_mesh.py [h]          # h = target element size, default 0.01

Subdomains (surface tags): fluid 11 = (2/3, 1) x (0, 1); source 12 = (1/3, 2/3) x (0, 1/6);
strip 13 = (0, 2/3) x (0.5, 0.7); solid 14 = the rest of (0, 2/3) x (0, 1).
Boundaries (line tags): left 1 (x = 0), bottom 2, right 3, top 4.
Surface tags start at 11 because meshio keys physical names by tag number only. Needs gmsh (pip install gmsh).
"""
import sys
from pathlib import Path

import gmsh

TOL = 1e-6          # gmsh pads OCC bounding boxes by about 1e-7


def build(h=0.01, out=Path(__file__).with_name("device.msh")):
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("device")
    occ = gmsh.model.occ
    rects = {"fluid": [(2 / 3, 0, 1 / 3, 1)],
             "source": [(1 / 3, 0, 1 / 3, 1 / 6)],
             "strip": [(0, 0.5, 2 / 3, 0.2)],
             "solid": [(0, 0, 1 / 3, 0.5), (1 / 3, 1 / 6, 1 / 3, 1 / 3), (0, 0.7, 2 / 3, 0.3)]}
    tags = {name: [occ.addRectangle(x, y, 0, w, hgt) for x, y, w, hgt in boxes] for name, boxes in rects.items()}
    every = [(2, t) for ts in tags.values() for t in ts]
    _, children = occ.fragment(every, [])
    occ.synchronize()

    # each input rectangle maps to the surfaces it became after fragmenting
    new = iter(children)
    for k, (name, ts) in enumerate(tags.items(), start=11):
        surf = sorted({t for _ in ts for _, t in next(new)})
        gmsh.model.addPhysicalGroup(2, surf, k, name)

    lines = {"left": lambda b: b[0] < TOL and b[3] < TOL,
             "bottom": lambda b: b[1] < TOL and b[4] < TOL,
             "right": lambda b: b[0] > 1 - TOL and b[3] > 1 - TOL,
             "top": lambda b: b[1] > 1 - TOL and b[4] > 1 - TOL}
    for k, (name, on) in enumerate(lines.items(), start=1):
        ids = [t for _, t in gmsh.model.getEntities(1) if on(gmsh.model.getBoundingBox(1, t))]
        gmsh.model.addPhysicalGroup(1, ids, k, name)

    gmsh.option.setNumber("Mesh.MeshSizeMax", h)
    gmsh.option.setNumber("Mesh.MeshSizeMin", h)
    gmsh.model.mesh.generate(2)
    gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
    gmsh.write(str(out))
    gmsh.finalize()
    return out


if __name__ == "__main__":
    print(build(float(sys.argv[1]) if len(sys.argv) > 1 else 0.01))
