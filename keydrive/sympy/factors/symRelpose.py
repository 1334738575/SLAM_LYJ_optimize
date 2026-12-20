import sys
from pathlib import Path

from sympy import *

sys.path.append(str(Path(__file__).resolve().parents[1]))

from variables import symPose3D


class Relpose:
    def __init__(self, pose1=None, pose2=None):
        self.errDim = 6
        self.name = "Relpose"
        self.pose1 = pose1 if pose1 is not None else symPose3D.Pose3D()
        self.pose2 = pose2 if pose2 is not None else symPose3D.Pose3D()

    def getSymbol(self, suf: str):
        self.relRSym = symbols(f"RRel{suf}:3(0:3)")
        self.reltSym = symbols(f"tRel{suf}:3")
        self.paramSym = self.relRSym + self.reltSym
        if not hasattr(self.pose1, "tanSym"):
            self.pose1.getSymbol(f"1{suf}")
        if not hasattr(self.pose2, "tanSym"):
            self.pose2.getSymbol(f"2{suf}")
        return self.relRSym, self.reltSym

    def _relative_measurement(self):
        relR = Matrix([
            self.relRSym[0:3],
            self.relRSym[3:6],
            self.relRSym[6:9],
        ])
        relt = Matrix([[self.reltSym[0]], [self.reltSym[1]], [self.reltSym[2]]])
        return symPose3D.Rt2T(relR, relt)

    def calErrAndJac(self):
        if not hasattr(self, "relRSym"):
            self.getSymbol("")

        finalT1 = self.pose1.update()
        finalT2 = self.pose2.update()
        relT = self._relative_measurement()

        # Residual is identity when relT equals inv(T1) * T2.
        deltaT = symPose3D.rigidInverse(finalT2) * finalT1 * relT

        self.err = Matrix([
            atan2(deltaT[1, 0], deltaT[0, 0]),
            asin(-deltaT[2, 0]),
            atan2(deltaT[2, 1], deltaT[2, 2]),
            deltaT[0, 3],
            deltaT[1, 3],
            deltaT[2, 3],
        ])
        return self.err

    def dump(self):
        if not hasattr(self, "err"):
            self.calErrAndJac()

        initValue = {
            sym: 0
            for sym in list(self.pose1.tanSym[:self.pose1.tanDim])
            + list(self.pose2.tanSym[:self.pose2.tanDim])
        }
        lines = []

        for i in range(self.errDim):
            lines.append(f"err{i} = {str(self.err[i].subs(initValue))}")

        for i in range(self.errDim):
            for j, sym in enumerate(self.pose1.tanSym[:self.pose1.tanDim]):
                jac = diff(self.err[i], sym).subs(initValue)
                lines.append(f"jac_e_{i}_T1_{j} = {str(jac)}")
            for j, sym in enumerate(self.pose2.tanSym[:self.pose2.tanDim]):
                jac = diff(self.err[i], sym).subs(initValue)
                lines.append(f"jac_e_{i}_T2_{j} = {str(jac)}")

        return "\n".join(lines)

    def codegen_symbol_replacements(self):
        replacements = self.pose1.codegen_symbol_replacements("pose1Data", "detPose1")
        replacements.update(self.pose2.codegen_symbol_replacements("pose2Data", "detPose2"))
        for i, sym in enumerate(self.relRSym):
            replacements[sym] = Symbol(f"relposeData[{self.pose1._pose_storage_index(i)}]")
        for i, sym in enumerate(self.reltSym):
            replacements[sym] = Symbol(f"relposeData[{9 + i}]")
        return replacements

    def codegen_target(self, left: str):
        parts = left.split("_")

        if left.startswith("err"):
            return f"err[{left[3:]}]"
        if len(parts) == 5 and parts[0] == "jac" and parts[1] == "e" and parts[3] == "T1":
            return f"jacPose1[{int(parts[2])} * {self.pose1.tanDim} + {int(parts[4])}]"
        if len(parts) == 5 and parts[0] == "jac" and parts[1] == "e" and parts[3] == "T2":
            return f"jacPose2[{int(parts[2])} * {self.pose2.tanDim} + {int(parts[4])}]"

        raise ValueError(f"Unsupported dump left value: {left}")

    def codegen_function_args(self):
        return [
            "const double *pose1Data",
            "const double *pose2Data",
            "const double *relposeData",
            "double *err",
            "double *jacPose1",
            "double *jacPose2",
        ]


if __name__ == "__main__":
    pose1 = symPose3D.Pose3D()
    pose2 = symPose3D.Pose3D()
    pose1.getSymbol("A")
    pose2.getSymbol("B")

    factor = Relpose(pose1, pose2)
    factor.getSymbol("AB")
    factor.calErrAndJac()
    print(factor.dump())
