from pathlib import Path

import sympy
from sympy.printing.c import ccode

from factors import symRelpose
from factors import symReproject
from variables import symPoint3D
from variables import symPose3D


def _parse_dump_line(line):
    left, right = line.split("=", 1)
    return left.strip(), sympy.sympify(right.strip())


def _factor_body_lines(factor):
    replacements = factor.codegen_symbol_replacements()
    assignments = []

    for line in factor.dump().splitlines():
        left, expr = _parse_dump_line(line)
        target = factor.codegen_target(left)
        assignments.append((target, expr.xreplace(replacements)))

    lines = []
    if getattr(factor, "codegen_cse", False):
        common, reduced = sympy.cse(
            [expr for _, expr in assignments],
            symbols=sympy.numbered_symbols("tmp"),
        )
        for symbol, expr in common:
            lines.append(f"const double {symbol} = {ccode(expr)};")
        assignments = [
            (target, expr)
            for (target, _), expr in zip(assignments, reduced)
        ]

    for target, expr in assignments:
        lines.append(f"{target} = {ccode(expr)};")

    return lines


def generateHeader(factor, outputPath=None):
    if not hasattr(factor, "err"):
        factor.calErrAndJac()

    className = f"OptFactor{factor.name}Func"
    outputPath = Path(outputPath or f"hpps/{className}.h")
    body = "\n".join(f"        {line}" for line in _factor_body_lines(factor))
    args = ",\n        ".join(factor.codegen_function_args())

    header = f"""#pragma once

#include <cmath>

namespace OPTIMIZE_KEY_LYJ
{{
    class {className}
    {{
    public:
        {className}() {{}}
        ~{className}() {{}}

        static void calErrAndJac(
            {args})
        {{
{body}
        }}
    }};
}}
"""

    outputPath.parent.mkdir(parents=True, exist_ok=True)
    outputPath.write_text(header, encoding="utf-8")
    return outputPath


def main():
    pose = symPose3D.Pose3D()
    point = symPoint3D.Point3D()
    pose.getSymbol("T")
    point.getSymbol("P")

    factor = symReproject.Reproject(pose, point)
    factor.getSymbol("")
    factor.calErrAndJac()
    print(f"generate: {generateHeader(factor)}")

    pose1 = symPose3D.Pose3D()
    pose2 = symPose3D.Pose3D()
    pose1.getSymbol("A")
    pose2.getSymbol("B")

    factor = symRelpose.Relpose(pose1, pose2)
    factor.getSymbol("AB")
    factor.calErrAndJac()
    print(f"generate: {generateHeader(factor)}")


if __name__ == "__main__":
    main()
