"""Find FEBio's node natural coordinates from FEBio's own shape functions.

    python febio_harness.py <FEBio source checkout> > febio_nodes.txt

Extracts each element's shape functions from FECore/FESolidElementShape.cpp,
FESurfaceElementShape.cpp and FEElementTraits.cpp (lines, beams), compiles them (needs a C++ compiler), evaluates them on a
lattice, and prints "class node r s t" where shape function `node` is 1 and all others 0.
The pyramid apex (FEPyra5 node 4) is 1 for every (r, s) at t = 1; derive.py uses (0, 0, 1).
"""

import pathlib
import subprocess
import sys
import tempfile

SOLIDS = [("FEHex8", 8), ("FETet4", 4), ("FEPenta6", 6), ("FEPenta15", 15), ("FETet10", 10), ("FEHex20", 20),
          ("FEHex27", 27), ("FEPyra5", 5)]  # fmt: skip
SURFACES = [("FEQuad4", 4), ("FEQuad8", 8), ("FEQuad9", 9), ("FETri3", 3), ("FETri6", 6)]
# Edges: FEBio has 2-node lines and 3-node beams (FECore/FEElementTraits.cpp).
LINES = [("FELine2_", 2), ("FEBeam3_", 3)]


def body(src: str, signature: str) -> str:
    i = src.index(signature)
    j = src.index("{", i)
    depth = 0
    for k in range(j, len(src)):
        depth += (src[k] == "{") - (src[k] == "}")
        if depth == 0:
            return src[j : k + 1]
    raise ValueError(signature)


def main(febio: pathlib.Path) -> None:
    out = ["#include <cstdio>", "#include <cmath>"]
    run = ["int main(){", " double H[32];", " double v[9]={-1,-0.5,0,0.5,1,1.0/3,2.0/3,-1.0/3,0.25};"]
    sources = (
        ("FESolidElementShape.cpp", SOLIDS, 3, "shape_fnc"),
        ("FESurfaceElementShape.cpp", SURFACES, 2, "shape_fnc"),
        ("FEElementTraits.cpp", LINES, 1, "shape"),
    )
    for fname, types, dim, method in sources:
        src = (febio / "FECore" / fname).read_text()
        args = "double* H, double r" + (", double s" if dim >= 2 else "") + (", double t" if dim == 3 else "")
        for cls, n in types:
            out.append(f"static void {cls}_fnc({args}) {body(src, f'void {cls}::{method}({args})')}")
            loops = (
                "for(int a=0;a<9;a++)"
                + ("for(int b=0;b<9;b++)" if dim >= 2 else "for(int b=0;b<1;b++)")
                + ("for(int c=0;c<9;c++)" if dim == 3 else "")
            )
            call = f"{cls}_fnc(H,v[a]" + (",v[b]" if dim >= 2 else "") + (",v[c]);" if dim == 3 else ");")
            s_val = "v[b]" if dim >= 2 else "0.0"
            t = "v[c]" if dim == 3 else "0.0"
            run.append(
                f" {loops}{{ {call} for(int i=0;i<{n};i++){{ bool ok=std::fabs(H[i]-1)<1e-9;"
                f" for(int j=0;j<{n}&&ok;j++) if(j!=i&&std::fabs(H[j])>1e-9) ok=false;"
                f' if(ok) printf("{cls} %d %g %g %g\\n",i,v[a],{s_val},{t}); }} }}'
            )
    run.append(" return 0;}")
    with tempfile.TemporaryDirectory() as d:
        cpp, exe = pathlib.Path(d) / "h.cpp", pathlib.Path(d) / "h"
        cpp.write_text("\n".join(out + run))
        subprocess.run(["c++", "-std=c++17", "-o", str(exe), str(cpp)], check=True)
        lines = subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout.splitlines()
    print("\n".join(sorted(lines, key=lambda s: (s.split()[0], int(s.split()[1])))))


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]))
