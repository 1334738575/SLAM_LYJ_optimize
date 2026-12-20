import sys
from pathlib import Path

from sympy import *

sys.path.append(str(Path(__file__).resolve().parents[1]))

from variables import symRotation3D


class RelRotation:
    def __init__(self, poseI=None, poseJ=None):
        self.errDim = 3
        self.name = "RelRotation"
        self.poseI = poseI if poseI is not None else symRotation3D.Rotation3D()
        self.poseJ = poseJ if poseJ is not None else symRotation3D.Rotation3D()

    def getSymbol(self, suf: str):
        self.relRSym = symbols(f"RRelRot{suf}:3(0:3)")
        self.paramSym = self.relRSym
        if not hasattr(self.poseI, "tanSym"):
            self.poseI.getSymbol(f"I{suf}")
        if not hasattr(self.poseJ, "tanSym"):
            self.poseJ.getSymbol(f"J{suf}")
        return self.relRSym

    def calErrAndJac(self):
        if not hasattr(self, "relRSym"):
            self.getSymbol("")

        Ri = self.poseI.update()
        Rj = self.poseJ.update()
        Rrel = Matrix([self.relRSym[0:3], self.relRSym[3:6], self.relRSym[6:9]])
        deltaR = Rj * Ri.transpose() * Rrel

        self.err = Matrix([
            atan2(deltaR[1, 0], deltaR[0, 0]),
            asin(-deltaR[2, 0]),
            atan2(deltaR[2, 1], deltaR[2, 2]),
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
        for i, sym in enumerate(self.relRSym):
            replacements[sym] = Symbol(f"relRData[{self.poseI._rotation_storage_index(i)}]")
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
            "const double *relRData",
            "double *err",
            "double *jacPoseI",
            "double *jacPoseJ",
        ]
