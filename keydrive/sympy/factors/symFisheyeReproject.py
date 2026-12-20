import sys
from pathlib import Path

from sympy import *

sys.path.append(str(Path(__file__).resolve().parents[1]))

from variables import symFisheyeCamera8
from variables import symPoint3D
from variables import symPose3D


class FisheyeReproject:
    def __init__(self, pose=None, point=None, camera=None):
        self.errDim = 2
        self.name = "FisheyeReproject"
        self.pose = pose if pose is not None else symPose3D.Pose3D()
        self.point = point if point is not None else symPoint3D.Point3D()
        self.camera = camera if camera is not None else symFisheyeCamera8.FisheyeCamera8()

    def getSymbol(self, suf: str):
        self.u, self.v = symbols(f"u{suf} v{suf}")
        self.paramSym = (self.u, self.v)
        if not hasattr(self.pose, "tanSym"):
            self.pose.getSymbol(suf)
        if not hasattr(self.point, "tanSym"):
            self.point.getSymbol(suf)
        if not hasattr(self.camera, "tanSym"):
            self.camera.getSymbol(suf)
        return self.u, self.v

    def calErrAndJac(self):
        if not hasattr(self, "u"):
            self.getSymbol("")

        finalTwc = self.pose.update()
        Rwc = finalTwc[:3, :3]
        twc = finalTwc[:3, 3]
        finalPw = self.point.update()
        finalCamera = self.camera.update()

        pc = Rwc.transpose() * (finalPw - twc)
        x = pc[0]
        y = pc[1]
        z = pc[2]
        r = sqrt(x * x + y * y)
        theta = atan2(r, z)
        theta2 = theta * theta
        theta4 = theta2 * theta2
        theta6 = theta4 * theta2
        theta8 = theta4 * theta4
        thetaD = theta * (1 + finalCamera[4] * theta2 + finalCamera[5] * theta4 + finalCamera[6] * theta6 + finalCamera[7] * theta8)
        scale = thetaD / r

        predU = finalCamera[0] * x * scale + finalCamera[2]
        predV = finalCamera[1] * y * scale + finalCamera[3]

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
            + list(self.camera.tanSym[:self.camera.tanDim])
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
            for j, sym in enumerate(self.camera.tanSym[:self.camera.tanDim]):
                jac = diff(self.err[i], sym).subs(initValue)
                lines.append(f"jac_e_{i}_C_{j} = {str(jac)}")

        return "\n".join(lines)

    def codegen_symbol_replacements(self):
        replacements = self.pose.codegen_symbol_replacements("poseData", "detPose")
        for i, sym in enumerate(self.point.dataSym[:self.point.dim]):
            replacements[sym] = Symbol(f"pointData[{i}]")
        for i, sym in enumerate(self.camera.dataSym[:self.camera.dim]):
            replacements[sym] = Symbol(f"cameraData[{i}]")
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
        if len(parts) == 5 and parts[0] == "jac" and parts[1] == "e" and parts[3] == "C":
            return f"jacCamera[{int(parts[2])} * {self.camera.tanDim} + {int(parts[4])}]"

        raise ValueError(f"Unsupported dump left value: {left}")

    def codegen_extra_params(self):
        return [f"const double &{sym}" for sym in self.paramSym]

    def codegen_function_args(self):
        return [
            "const double *poseData",
            "const double *pointData",
            "const double *cameraData",
            "double *err",
            "double *jacPose",
            "double *jacPoint",
            "double *jacCamera",
        ] + self.codegen_extra_params()


if __name__ == "__main__":
    pose = symPose3D.Pose3D()
    point = symPoint3D.Point3D()
    camera = symFisheyeCamera8.FisheyeCamera8()
    pose.getSymbol("T")
    point.getSymbol("P")
    camera.getSymbol("C")

    factor = FisheyeReproject(pose, point, camera)
    factor.getSymbol("Obs")
    factor.calErrAndJac()
    print(factor.dump())
