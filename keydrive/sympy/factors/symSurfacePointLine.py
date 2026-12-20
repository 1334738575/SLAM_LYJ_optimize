import sys
from pathlib import Path

from sympy import *

sys.path.append(str(Path(__file__).resolve().parents[1]))

from variables import symPose3D


class SurfacePointLine:
    """Point from camera I to the 3D line observed in camera J."""

    def __init__(self, poseI=None, poseJ=None):
        self.errDim = 2
        self.name = "SurfacePointLine"
        self.poseI = poseI if poseI is not None else symPose3D.Pose3D()
        self.poseJ = poseJ if poseJ is not None else symPose3D.Pose3D()

    def getSymbol(self, suf: str):
        self.pointISym = symbols(f"pointI{suf}:3")
        self.pointJSym = symbols(f"pointJ{suf}:3")
        self.normalJSym = symbols(f"normalJ{suf}:3")
        self.crossNormalJSym = symbols(f"crossNormalJ{suf}:3")
        self.paramSym = (
            self.pointISym
            + self.pointJSym
            + self.normalJSym
            + self.crossNormalJSym
        )
        if not hasattr(self.poseI, "tanSym"):
            self.poseI.getSymbol(f"I{suf}")
        if not hasattr(self.poseJ, "tanSym"):
            self.poseJ.getSymbol(f"J{suf}")
        return self.paramSym

    @staticmethod
    def _vector(symbols3):
        return Matrix([[symbols3[0]], [symbols3[1]], [symbols3[2]]])

    def calErrAndJac(self):
        if not hasattr(self, "pointISym"):
            self.getSymbol("")

        Twi = self.poseI.update()
        Twj = self.poseJ.update()
        Rwi = Twi[:3, :3]
        twi = Twi[:3, 3]
        Rwj = Twj[:3, :3]
        twj = Twj[:3, 3]

        pointI = self._vector(self.pointISym)
        pointJ = self._vector(self.pointJSym)
        normalJ = self._vector(self.normalJSym)
        crossNormalJ = self._vector(self.crossNormalJSym)

        pointIw = Rwi * pointI + twi
        pointJw = Rwj * pointJ + twj
        normalJw = Rwj * normalJ
        crossNormalJw = Rwj * crossNormalJ
        pointDelta = pointIw - pointJw

        self.err = Matrix([
            normalJw.dot(pointDelta),
            crossNormalJw.dot(pointDelta),
        ])
        return self.err

    def dump(self):
        if not hasattr(self, "err"):
            self.calErrAndJac()

        initValue = {
            sym: 0
            for sym in list(self.poseI.tanSym[:self.poseI.tanDim])
            + list(self.poseJ.tanSym[:self.poseJ.tanDim])
        }
        lines = []
        for i in range(self.errDim):
            lines.append(f"err{i} = {str(self.err[i].subs(initValue))}")
        for i in range(self.errDim):
            for j, sym in enumerate(self.poseI.tanSym[:self.poseI.tanDim]):
                jac = diff(self.err[i], sym).subs(initValue)
                lines.append(f"jac_e_{i}_I_{j} = {str(jac)}")
            for j, sym in enumerate(self.poseJ.tanSym[:self.poseJ.tanDim]):
                jac = diff(self.err[i], sym).subs(initValue)
                lines.append(f"jac_e_{i}_J_{j} = {str(jac)}")
        return "\n".join(lines)

    def codegen_symbol_replacements(self):
        replacements = self.poseI.codegen_symbol_replacements("poseIData", "detPoseI")
        replacements.update(self.poseJ.codegen_symbol_replacements("poseJData", "detPoseJ"))
        groups = [
            (self.pointISym, "pointI"),
            (self.pointJSym, "pointJ"),
            (self.normalJSym, "normalJ"),
            (self.crossNormalJSym, "crossNormalJ"),
        ]
        for symbols3, data_name in groups:
            for i, sym in enumerate(symbols3):
                replacements[sym] = Symbol(f"{data_name}[{i}]")
        return replacements

    def codegen_target(self, left: str):
        parts = left.split("_")
        if left.startswith("err"):
            return f"err[{left[3:]}]"
        if len(parts) == 5 and parts[0] == "jac" and parts[1] == "e" and parts[3] == "I":
            return f"jacPoseI[{int(parts[2])} * {self.poseI.tanDim} + {int(parts[4])}]"
        if len(parts) == 5 and parts[0] == "jac" and parts[1] == "e" and parts[3] == "J":
            return f"jacPoseJ[{int(parts[2])} * {self.poseJ.tanDim} + {int(parts[4])}]"
        raise ValueError(f"Unsupported dump left value: {left}")

    def codegen_function_args(self):
        return [
            "const double *poseIData",
            "const double *poseJData",
            "const double *pointI",
            "const double *pointJ",
            "const double *normalJ",
            "const double *crossNormalJ",
            "double *err",
            "double *jacPoseI",
            "double *jacPoseJ",
        ]


if __name__ == "__main__":
    factor = SurfacePointLine()
    factor.getSymbol("")
    factor.calErrAndJac()
    print(factor.dump())
