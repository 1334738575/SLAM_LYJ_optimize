import sys
from pathlib import Path

from sympy import *

sys.path.append(str(Path(__file__).resolve().parents[1]))

from variables import symPoint3D
from variables import symPose3D


class Reproject:
    def __init__(self, pose=None, point=None):
        self.errDim = 2
        self.name = "Reproject"
        self.pose = pose if pose is not None else symPose3D.Pose3D()
        self.point = point if point is not None else symPoint3D.Point3D()

    def getSymbol(self, suf: str):
        self.u, self.v = symbols(f"u{suf} v{suf}")
        self.fx, self.fy, self.cx, self.cy = symbols(f"fx{suf} fy{suf} cx{suf} cy{suf}")
        self.paramSym = (self.u, self.v, self.fx, self.fy, self.cx, self.cy)
        if not hasattr(self.pose, "tanSym"):
            self.pose.getSymbol(suf)
        if not hasattr(self.point, "tanSym"):
            self.point.getSymbol(suf)
        return self.u, self.v, self.fx, self.fy, self.cx, self.cy

    def calErrAndJac(self):
        if not hasattr(self, "u"):
            self.getSymbol("")

        finalTwc = self.pose.update()
        Rwc = finalTwc[:3, :3]
        twc = finalTwc[:3, 3]
        finalPw = self.point.update()

        pc = Rwc.transpose() * (finalPw - twc)
        predU = self.fx * pc[0] / pc[2] + self.cx
        predV = self.fy * pc[1] / pc[2] + self.cy

        self.err = Matrix([
            predU - self.u,
            predV - self.v,
        ])
        return self.err

    def dump(self):
        if not hasattr(self, "err"):
            self.calErrAndJac()

        initValue = {
            sym: 0
            for sym in list(self.pose.tanSym[:self.pose.tanDim])
            + list(self.point.tanSym[:self.point.tanDim])
        }
        lines = []

        for i in range(self.errDim):
            lines.append(f"err{i} = {str(self.err[i].subs(initValue))}")

        for i in range(self.errDim):
            for j, sym in enumerate(self.pose.tanSym[:self.pose.tanDim]):
                jac = diff(self.err[i], sym).subs(initValue)
                lines.append(f"jac_e_{i}_T_{j} = {str(jac)}")
            for j, sym in enumerate(self.point.tanSym[:self.point.tanDim]):
                jac = diff(self.err[i], sym).subs(initValue)
                lines.append(f"jac_e_{i}_P_{j} = {str(jac)}")

        return "\n".join(lines)

    def codegen_symbol_replacements(self):
        replacements = self.pose.codegen_symbol_replacements("poseData", "detPose")
        for i, sym in enumerate(self.point.dataSym[:self.point.dim]):
            replacements[sym] = Symbol(f"pointData[{i}]")
        for sym in self.paramSym:
            replacements[sym] = Symbol(str(sym))
        return replacements

    def codegen_target(self, left: str):
        parts = left.split("_")

        if left.startswith("err"):
            return f"err[{left[3:]}]"
        if len(parts) == 5 and parts[0] == "jac" and parts[1] == "e" and parts[3] == "T":
            return f"jacPose[{int(parts[2])} * {self.pose.tanDim} + {int(parts[4])}]"
        if len(parts) == 5 and parts[0] == "jac" and parts[1] == "e" and parts[3] == "P":
            return f"jacPoint[{int(parts[2])} * {self.point.tanDim} + {int(parts[4])}]"

        raise ValueError(f"Unsupported dump left value: {left}")

    def codegen_extra_params(self):
        return [f"const double &{sym}" for sym in self.paramSym]

    def codegen_function_args(self):
        return [
            "const double *poseData",
            "const double *pointData",
            "double *err",
            "double *jacPose",
            "double *jacPoint",
        ] + self.codegen_extra_params()


if __name__ == "__main__":
    pose = symPose3D.Pose3D()
    point = symPoint3D.Point3D()
    pose.getSymbol("T")
    point.getSymbol("P")

    factor = Reproject(pose, point)
    factor.getSymbol("Obs")
    factor.calErrAndJac()
    print(factor.dump())
