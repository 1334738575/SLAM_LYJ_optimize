import sys
from pathlib import Path

import factorSymToCode
import varSymToCode
from factors import symRelpose
from factors import symFisheyeReproject
from factors import symFrameCameraReproject
from factors import symEpipolar
from factors import symLineReproject
from factors import symReproject
from factors import symRelTranslationDirection
from factors import symRelTranslationDistance
from factors import symSurfacePointLine
from variables import symFisheyeCamera8
from variables import symLine3D
from variables import symPoint3D
from variables import symPose3D


ROOT_DIR = Path(__file__).resolve().parents[1]
VARIABLE_OUTPUT_DIR = ROOT_DIR / "Variable" / "generated"
FACTOR_OUTPUT_DIR = ROOT_DIR / "Factor" / "generated"

# Users can edit these lists to declare which headers should be generated.
VARIABLES = [
    {
        "name": "Pose3D",
        "factory": symPose3D.Pose3D,
        "symbol_suffix": "A",
        "output": "OptVarPose3DFunc.h",
    },
    {
        "name": "Point3D",
        "factory": symPoint3D.Point3D,
        "symbol_suffix": "A",
        "output": "OptVarPoint3DFunc.h",
    },
    {
        "name": "Line3D",
        "factory": symLine3D.Line3D,
        "symbol_suffix": "A",
        "output": "OptVarLine3DFunc.h",
    },
    {
        "name": "FisheyeCamera8",
        "factory": symFisheyeCamera8.FisheyeCamera8,
        "symbol_suffix": "A",
        "output": "OptVarFisheyeCamera8Func.h",
    },
]

FACTORS = [
    {
        "name": "Reproject",
        "factory": "reproject",
        "output": "OptFactorReprojectFunc.h",
    },
    {
        "name": "FisheyeReproject",
        "factory": "fisheye_reproject",
        "output": "OptFactorFisheyeReprojectFunc.h",
    },
    {
        "name": "FrameCameraReproject",
        "factory": "frame_camera_reproject",
        "output": "OptFactorFrameCameraReprojectFunc.h",
    },
    {
        "name": "LineReproject",
        "factory": "line_reproject",
        "output": "OptFactorLineReprojectFunc.h",
    },
    {
        "name": "Epipolar",
        "factory": "epipolar",
        "output": "OptFactorEpipolarFunc.h",
    },
    {
        "name": "Relpose",
        "factory": "relpose",
        "output": "OptFactorRelposeFunc.h",
    },
    {
        "name": "RelTranslationDirection",
        "factory": "rel_translation_direction",
        "output": "OptFactorRelTranslationDirectionFunc.h",
    },
    {
        "name": "RelTranslationDistance",
        "factory": "rel_translation_distance",
        "output": "OptFactorRelTranslationDistanceFunc.h",
    },
    {
        "name": "SurfacePointLine",
        "factory": "surface_point_line",
        "output": "OptFactorSurfacePointLineFunc.h",
    },
]


def _output_path(entry, output_dir):
    output = entry.get("output")
    if output is None:
        return None
    output = Path(output)
    if output.is_absolute():
        return output
    return output_dir / output


def _make_variable(entry):
    variable = entry["factory"]()
    variable.getSymbol(entry.get("symbol_suffix", ""))
    variable.update()
    return variable


def _make_factor(entry):
    factory = entry["factory"]

    if factory == "reproject":
        pose = symPose3D.Pose3D()
        point = symPoint3D.Point3D()
        pose.getSymbol(entry.get("pose_suffix", "T"))
        point.getSymbol(entry.get("point_suffix", "P"))

        factor = symReproject.Reproject(pose, point)
        factor.getSymbol(entry.get("param_suffix", ""))
        return factor

    if factory == "relpose":
        pose1 = symPose3D.Pose3D()
        pose2 = symPose3D.Pose3D()
        pose1.getSymbol(entry.get("pose1_suffix", "A"))
        pose2.getSymbol(entry.get("pose2_suffix", "B"))

        factor = symRelpose.Relpose(pose1, pose2)
        factor.getSymbol(entry.get("param_suffix", "AB"))
        return factor

    if factory == "rel_translation_direction":
        factor = symRelTranslationDirection.RelTranslationDirection()
        factor.getSymbol(entry.get("param_suffix", ""))
        return factor

    if factory == "fisheye_reproject":
        pose = symPose3D.Pose3D()
        point = symPoint3D.Point3D()
        camera = symFisheyeCamera8.FisheyeCamera8()
        pose.getSymbol(entry.get("pose_suffix", "T"))
        point.getSymbol(entry.get("point_suffix", "P"))
        camera.getSymbol(entry.get("camera_suffix", "C"))

        factor = symFisheyeReproject.FisheyeReproject(pose, point, camera)
        factor.getSymbol(entry.get("param_suffix", ""))
        return factor

    if factory == "frame_camera_reproject":
        frame_pose = symPose3D.Pose3D()
        camera_to_frame = symPose3D.Pose3D()
        point = symPoint3D.Point3D()
        frame_pose.getSymbol(entry.get("frame_pose_suffix", "F"))
        camera_to_frame.getSymbol(entry.get("camera_to_frame_suffix", "FC"))
        point.getSymbol(entry.get("point_suffix", "P"))

        factor = symFrameCameraReproject.FrameCameraReproject(
            frame_pose, camera_to_frame, point)
        factor.getSymbol(entry.get("param_suffix", ""))
        return factor

    if factory == "line_reproject":
        pose = symPose3D.Pose3D()
        line = symLine3D.Line3D()
        pose.getSymbol(entry.get("pose_suffix", "T"))
        line.getSymbol(entry.get("line_suffix", "L"))

        factor = symLineReproject.LineReproject(pose, line)
        factor.getSymbol(entry.get("param_suffix", ""))
        return factor

    if factory == "epipolar":
        pose_i = symPose3D.Pose3D()
        pose_j = symPose3D.Pose3D()
        pose_i.getSymbol(entry.get("pose_i_suffix", "I"))
        pose_j.getSymbol(entry.get("pose_j_suffix", "J"))

        factor = symEpipolar.Epipolar(pose_i, pose_j)
        factor.getSymbol(entry.get("param_suffix", ""))
        return factor

    if factory == "rel_translation_distance":
        factor = symRelTranslationDistance.RelTranslationDistance()
        factor.getSymbol(entry.get("param_suffix", ""))
        return factor

    if factory == "surface_point_line":
        pose_i = symPose3D.Pose3D()
        pose_j = symPose3D.Pose3D()
        pose_i.getSymbol(entry.get("pose_i_suffix", "I"))
        pose_j.getSymbol(entry.get("pose_j_suffix", "J"))

        factor = symSurfacePointLine.SurfacePointLine(pose_i, pose_j)
        factor.getSymbol(entry.get("param_suffix", ""))
        return factor

    if callable(factory):
        return factory(entry)

    raise ValueError(f"Unsupported factor factory: {factory}")


def generate_variables(output_dir=VARIABLE_OUTPUT_DIR):
    paths = []
    for entry in VARIABLES:
        variable = _make_variable(entry)
        paths.append(varSymToCode.generateHeader(variable, _output_path(entry, output_dir)))
    return paths


def generate_factors(output_dir=FACTOR_OUTPUT_DIR):
    paths = []
    for entry in FACTORS:
        factor = _make_factor(entry)
        factor.calErrAndJac()
        paths.append(factorSymToCode.generateHeader(factor, _output_path(entry, output_dir)))
    return paths


def main(argv=None):
    argv = list(sys.argv if argv is None else argv)
    variable_output_dir = Path(argv[1]) if len(argv) > 1 else VARIABLE_OUTPUT_DIR
    factor_output_dir = Path(argv[2]) if len(argv) > 2 else FACTOR_OUTPUT_DIR

    generated = generate_variables(variable_output_dir) + generate_factors(factor_output_dir)
    for path in generated:
        print(f"generate: {path}")


if __name__ == "__main__":
    main()
