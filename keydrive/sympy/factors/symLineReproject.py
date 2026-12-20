import sys
from pathlib import Path

from sympy import *

sys.path.append(str(Path(__file__).resolve().parents[1]))

from variables import symLine3D
from variables import symPose3D


class LineReproject:
    def __init__(self, pose=None, line=None):
        self.errDim = 2
        self.name = "LineReproject"
        self.pose = pose if pose is not None else symPose3D.Pose3D()
        self.line = line if line is not None else symLine3D.Line3D()

    def getSymbol(self, suf: str):
        self.u0, self.v0, self.u1, self.v1 = symbols(f"u0{suf} v0{suf} u1{suf} v1{suf}")
        self.fx, self.fy, self.cx, self.cy = symbols(f"fx{suf} fy{suf} cx{suf} cy{suf}")
        self.paramSym = (
            self.u0, self.v0, self.u1, self.v1,
            self.fx, self.fy, self.cx, self.cy,
        )
        if not hasattr(self.pose, "tanSym"):
            self.pose.getSymbol(suf)
        if not hasattr(self.line, "tanSym"):
            self.line.getSymbol(suf)
        return self.paramSym

    def calErrAndJac(self):
        if not hasattr(self, "u0"):
            self.getSymbol("")

        Twc = self.pose.update()
        Rwc = Twc[:3, :3]
        twc = Twc[:3, 3]
        moment_w, direction_w = self.line.getPlucker()

        Rcw = Rwc.transpose()
        tcw = -Rcw * twc
        direction_c = Rcw * direction_w
        moment_c = Rcw * moment_w + tcw.cross(direction_c)

        line_a = moment_c[0] / self.fx
        line_b = moment_c[1] / self.fy
        line_c = moment_c[2] - self.cx * line_a - self.cy * line_b
        line_norm = sqrt(line_a ** 2 + line_b ** 2) + Float("1e-12")

        self.err = Matrix([
            (line_a * self.u0 + line_b * self.v0 + line_c) / line_norm,
            (line_a * self.u1 + line_b * self.v1 + line_c) / line_norm,
        ])
        return self.err

    def dump(self):
        if not hasattr(self, "err"):
            self.calErrAndJac()

        initValue = {
            sym: 0
            for sym in list(self.pose.tanSym[:self.pose.tanDim])
            + list(self.line.tanSym[:self.line.tanDim])
        }
        lines = []
        for i in range(self.errDim):
            lines.append(f"err{i} = {str(self.err[i].subs(initValue))}")
        for i in range(self.errDim):
            for j, sym in enumerate(self.pose.tanSym[:self.pose.tanDim]):
                jac = diff(self.err[i], sym).subs(initValue)
                lines.append(f"jac_e_{i}_T_{j} = {str(jac)}")
            for j, sym in enumerate(self.line.tanSym[:self.line.tanDim]):
                jac = diff(self.err[i], sym).subs(initValue)
                lines.append(f"jac_e_{i}_L_{j} = {str(jac)}")
        return "\n".join(lines)

    def codegen_symbol_replacements(self):
        replacements = self.pose.codegen_symbol_replacements("poseData", "detPose")
        replacements.update(self.line.codegen_symbol_replacements("lineData", "detLine"))
        for sym in self.paramSym:
            replacements[sym] = Symbol(str(sym))
        return replacements

    def codegen_target(self, left: str):
        parts = left.split("_")
        if left.startswith("err"):
            return f"err[{left[3:]}]"
        if len(parts) == 5 and parts[0] == "jac" and parts[1] == "e" and parts[3] == "T":
            return f"jacPose[{int(parts[2])} * {self.pose.tanDim} + {int(parts[4])}]"
        if len(parts) == 5 and parts[0] == "jac" and parts[1] == "e" and parts[3] == "L":
            return f"jacLine[{int(parts[2])} * {self.line.tanDim} + {int(parts[4])}]"
        raise ValueError(f"Unsupported dump left value: {left}")

    def codegen_function_args(self):
        return [
            "const double *poseData",
            "const double *lineData",
            "double *err",
            "double *jacPose",
            "double *jacLine",
        ] + [f"const double &{sym}" for sym in self.paramSym]


if __name__ == "__main__":
    pose = symPose3D.Pose3D()
    line = symLine3D.Line3D()
    pose.getSymbol("T")
    line.getSymbol("L")
    factor = LineReproject(pose, line)
    factor.getSymbol("Obs")
    factor.calErrAndJac()
    print(factor.dump())
