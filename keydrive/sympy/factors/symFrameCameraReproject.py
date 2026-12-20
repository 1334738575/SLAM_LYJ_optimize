import sys
from pathlib import Path

from sympy import Matrix, Symbol, diff, symbols

sys.path.append(str(Path(__file__).resolve().parents[1]))

import factorSymToCode
from variables import symPoint3D
from variables import symPose3D


ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT_DIR / "Factor" / "generated" / "OptFactorFrameCameraReprojectFunc.h"


class FrameCameraReproject:
    """One pinhole observation from a fixed camera mounted on an optimized frame."""

    def __init__(self, frame_pose=None, camera_to_frame=None, point=None):
        self.errDim = 2
        self.name = "FrameCameraReproject"
        self.codegen_cse = True
        self.frame_pose = frame_pose if frame_pose is not None else symPose3D.Pose3D()
        self.camera_to_frame = camera_to_frame if camera_to_frame is not None else symPose3D.Pose3D()
        self.point = point if point is not None else symPoint3D.Point3D()

    def getSymbol(self, suf: str):
        self.u, self.v = symbols(f"u{suf} v{suf}")
        self.fx, self.fy, self.cx, self.cy = symbols(f"fx{suf} fy{suf} cx{suf} cy{suf}")
        self.paramSym = (self.u, self.v, self.fx, self.fy, self.cx, self.cy)
        if not hasattr(self.frame_pose, "tanSym"):
            self.frame_pose.getSymbol(f"F{suf}")
        if not hasattr(self.camera_to_frame, "dataSym"):
            self.camera_to_frame.getSymbol(f"FC{suf}")
        if not hasattr(self.point, "tanSym"):
            self.point.getSymbol(f"P{suf}")
        return self.paramSym

    def calErrAndJac(self):
        if not hasattr(self, "u"):
            self.getSymbol("")

        final_t_wf = self.frame_pose.update()
        fixed_t_fc = self.camera_to_frame.getMatrix()
        final_t_wc = final_t_wf * fixed_t_fc
        r_wc = final_t_wc[:3, :3]
        t_wc = final_t_wc[:3, 3]
        final_p_w = self.point.update()

        p_c = r_wc.transpose() * (final_p_w - t_wc)
        pred_u = self.fx * p_c[0] / p_c[2] + self.cx
        pred_v = self.fy * p_c[1] / p_c[2] + self.cy
        self.err = Matrix([pred_u - self.u, pred_v - self.v])
        return self.err

    def dump(self):
        if not hasattr(self, "err"):
            self.calErrAndJac()

        zero_tangent = {
            sym: 0
            for sym in list(self.frame_pose.tanSym[:self.frame_pose.tanDim])
            + list(self.point.tanSym[:self.point.tanDim])
        }
        lines = []
        for residual_index in range(self.errDim):
            lines.append(f"err{residual_index} = {self.err[residual_index].subs(zero_tangent)}")
        for residual_index in range(self.errDim):
            for tangent_index, sym in enumerate(self.frame_pose.tanSym[:self.frame_pose.tanDim]):
                jacobian = diff(self.err[residual_index], sym).subs(zero_tangent)
                lines.append(f"jac_e_{residual_index}_F_{tangent_index} = {jacobian}")
            for tangent_index, sym in enumerate(self.point.tanSym[:self.point.tanDim]):
                jacobian = diff(self.err[residual_index], sym).subs(zero_tangent)
                lines.append(f"jac_e_{residual_index}_P_{tangent_index} = {jacobian}")
        return "\n".join(lines)

    def codegen_symbol_replacements(self):
        replacements = self.frame_pose.codegen_symbol_replacements("framePoseData", "detFramePose")
        replacements.update(
            self.camera_to_frame.codegen_symbol_replacements("cameraToFrameData", "unusedCameraDelta")
        )
        for index, sym in enumerate(self.point.dataSym[:self.point.dim]):
            replacements[sym] = Symbol(f"pointData[{index}]")
        for sym in self.paramSym:
            replacements[sym] = Symbol(str(sym))
        return replacements

    def codegen_target(self, left: str):
        parts = left.split("_")
        if left.startswith("err"):
            return f"err[{left[3:]}]"
        if len(parts) == 5 and parts[0] == "jac" and parts[1] == "e" and parts[3] == "F":
            return f"jacFramePose[{int(parts[2]) * self.frame_pose.tanDim + int(parts[4])}]"
        if len(parts) == 5 and parts[0] == "jac" and parts[1] == "e" and parts[3] == "P":
            return f"jacPoint[{int(parts[2]) * self.point.tanDim + int(parts[4])}]"
        raise ValueError(f"Unsupported dump left value: {left}")

    def codegen_function_args(self):
        return [
            "const double *framePoseData",
            "const double *cameraToFrameData",
            "const double *pointData",
            "double *err",
            "double *jacFramePose",
            "double *jacPoint",
        ] + [f"const double &{sym}" for sym in self.paramSym]


def make_default_factor():
    frame_pose = symPose3D.Pose3D()
    camera_to_frame = symPose3D.Pose3D()
    point = symPoint3D.Point3D()
    frame_pose.getSymbol("F")
    camera_to_frame.getSymbol("FC")
    point.getSymbol("P")
    factor = FrameCameraReproject(frame_pose, camera_to_frame, point)
    factor.getSymbol("Obs")
    factor.calErrAndJac()
    return factor


def generate_header(output_path=DEFAULT_OUTPUT):
    return factorSymToCode.generateHeader(make_default_factor(), output_path)


if __name__ == "__main__":
    print(f"generate: {generate_header()}")
