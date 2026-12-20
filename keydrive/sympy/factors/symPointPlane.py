import sys
from pathlib import Path

from sympy import *

sys.path.append(str(Path(__file__).resolve().parents[1]))

from variables import symPoint3D


class PointPlane:
    def __init__(self, point=None):
        self.errDim = 1
        self.name = "PointPlane"
        self.point = point if point is not None else symPoint3D.Point3D()

    def getSymbol(self, suf: str):
        self.planeSym = symbols(f"plane{suf}:4")
        self.paramSym = self.planeSym
        if not hasattr(self.point, "tanSym"):
            self.point.getSymbol(suf)
        return self.planeSym

    def calErrAndJac(self):
        if not hasattr(self, "planeSym"):
            self.getSymbol("")

        finalP = self.point.update()
        nx, ny, nz, d = self.planeSym

        self.err = Matrix([
            nx * finalP[0] + ny * finalP[1] + nz * finalP[2] + d,
        ])
        return self.err

    def dump(self):
        if not hasattr(self, "err"):
            self.calErrAndJac()

        initValue = {sym: 0 for sym in self.point.tanSym[:self.point.tanDim]}
        lines = []

        for i in range(self.errDim):
            lines.append(f"err{i} = {str(self.err[i].subs(initValue))}")

        for i in range(self.errDim):
            for j, sym in enumerate(self.point.tanSym[:self.point.tanDim]):
                jac = diff(self.err[i], sym).subs(initValue)
                lines.append(f"jac_e_{i}_P_{j} = {str(jac)}")

        return "\n".join(lines)

    def codegen_symbol_replacements(self):
        replacements = {}
        for i, sym in enumerate(self.point.dataSym[:self.point.dim]):
            replacements[sym] = Symbol(f"pointData[{i}]")
        for sym in self.paramSym:
            replacements[sym] = Symbol(str(sym))
        return replacements

    def codegen_target(self, left: str):
        parts = left.split("_")

        if left.startswith("err"):
            return f"err[{left[3:]}]"
        if len(parts) == 5 and parts[0] == "jac" and parts[1] == "e" and parts[3] == "P":
            return f"jacPoint[{int(parts[2])} * {self.point.tanDim} + {int(parts[4])}]"

        raise ValueError(f"Unsupported dump left value: {left}")

    def codegen_extra_params(self):
        return [f"const double &{sym}" for sym in self.paramSym]

    def codegen_function_args(self):
        return [
            "const double *pointData",
            "double *err",
            "double *jacPoint",
        ] + self.codegen_extra_params()


if __name__ == "__main__":
    point = symPoint3D.Point3D()
    point.getSymbol("P")

    factor = PointPlane(point)
    factor.getSymbol("")
    factor.calErrAndJac()
    print(factor.dump())
