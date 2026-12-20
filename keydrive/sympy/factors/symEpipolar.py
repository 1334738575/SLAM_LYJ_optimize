import sys
from pathlib import Path

from sympy import *

sys.path.append(str(Path(__file__).resolve().parents[1]))

from variables import symPose3D


def skew(v):
    return Matrix([
        [0, -v[2], v[1]],
        [v[2], 0, -v[0]],
        [-v[1], v[0], 0],
    ])


class Epipolar:
    def __init__(self, poseI=None, poseJ=None):
        self.errDim = 1
        self.name = "Epipolar"
        self.poseI = poseI if poseI is not None else symPose3D.Pose3D()
        self.poseJ = poseJ if poseJ is not None else symPose3D.Pose3D()

    def getSymbol(self, suf: str):
        self.rayISym = symbols(f"rayI{suf}:3")
        self.rayJSym = symbols(f"rayJ{suf}:3")
        self.paramSym = self.rayISym + self.rayJSym
        if not hasattr(self.poseI, "tanSym"):
            self.poseI.getSymbol(f"I{suf}")
        if not hasattr(self.poseJ, "tanSym"):
            self.poseJ.getSymbol(f"J{suf}")
        return self.rayISym, self.rayJSym

    def calErrAndJac(self):
        if not hasattr(self, "rayISym"):
            self.getSymbol("")

        Twi = self.poseI.update()
        Twj = self.poseJ.update()
        Rwi = Twi[:3, :3]
        twi = Twi[:3, 3]
        Rwj = Twj[:3, :3]
        twj = Twj[:3, 3]

        rayI = Matrix([[self.rayISym[0]], [self.rayISym[1]], [self.rayISym[2]]])
        rayJ = Matrix([[self.rayJSym[0]], [self.rayJSym[1]], [self.rayJSym[2]]])
        rayIw = Rwi * rayI
        rayJw = Rwj * rayJ
        baseline = twj - twi

        sqrt_two = Float("1.4142135623730951")
        essentialNorm = sqrt_two * sqrt(baseline.dot(baseline)) + Float("1e-8")

        self.err = Matrix([
            rayIw.cross(rayJw).dot(baseline) / essentialNorm,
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

        lines.append(f"err0 = {str(self.err[0].subs(initValue))}")
        for j, sym in enumerate(self.poseI.tanSym[:self.poseI.tanDim]):
            jac = diff(self.err[0], sym).subs(initValue)
            lines.append(f"jac_e_0_I_{j} = {str(jac)}")
        for j, sym in enumerate(self.poseJ.tanSym[:self.poseJ.tanDim]):
            jac = diff(self.err[0], sym).subs(initValue)
            lines.append(f"jac_e_0_J_{j} = {str(jac)}")

        return "\n".join(lines)

    def codegen_symbol_replacements(self):
        replacements = self.poseI.codegen_symbol_replacements("poseIData", "detPoseI")
        replacements.update(self.poseJ.codegen_symbol_replacements("poseJData", "detPoseJ"))
        for i, sym in enumerate(self.rayISym):
            replacements[sym] = Symbol(f"rayI[{i}]")
        for i, sym in enumerate(self.rayJSym):
            replacements[sym] = Symbol(f"rayJ[{i}]")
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
            "const double *rayI",
            "const double *rayJ",
            "double *err",
            "double *jacPoseI",
            "double *jacPoseJ",
        ]


if __name__ == "__main__":
    poseI = symPose3D.Pose3D()
    poseJ = symPose3D.Pose3D()
    poseI.getSymbol("I")
    poseJ.getSymbol("J")

    factor = Epipolar(poseI, poseJ)
    factor.getSymbol("")
    factor.calErrAndJac()
    print(factor.dump())
