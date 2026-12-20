from sympy import *
import sympy
from sympy.utilities.codegen import codegen
from sympy.printing.c import ccode
from sympy.matrices.matrixbase import MatrixBase
from pathlib import Path

from variables import symPoint3D
from variables import symPose3D


def _apply_init_value(expr, initValue):
    if initValue is None:
        return expr
    return expr.subs(initValue)


def _expr_to_code(expr, initValue=None):
    expr = _apply_init_value(expr, initValue)
    return ccode(expr)


def _line_to_code(line, initValue=None, valueType="ValueType"):
    line = line.strip()
    if not line:
        return ""

    if line.endswith(";"):
        line = line[:-1].strip()

    if "=" not in line:
        return _expr_to_code(sympy.sympify(line), initValue)

    left, right = line.split("=", 1)
    left = left.strip()
    right = right.strip()
    expr = sympy.sympify(right)

    if " " not in left:
        left = f"{valueType} {left}"

    return f"{left} = {_expr_to_code(expr, initValue)};"


def transformSymbolToCode(symExpression, initValue=None, valueType="ValueType", name="out"):
    if isinstance(symExpression, str):
        lines = [
            _line_to_code(line, initValue, valueType)
            for line in symExpression.splitlines()
        ]
        return "\n".join(line for line in lines if line)

    if isinstance(symExpression, MatrixBase):
        lines = []
        for i in range(symExpression.rows):
            for j in range(symExpression.cols):
                code = _expr_to_code(symExpression[i, j], initValue)
                lines.append(f"{valueType} {name}{i}{j} = {code};")
        return "\n".join(lines)

    if isinstance(symExpression, (list, tuple)):
        lines = []
        for i, expr in enumerate(symExpression):
            code = _expr_to_code(expr, initValue)
            lines.append(f"{valueType} {name}{i} = {code};")
        return "\n".join(lines)

    return _expr_to_code(symExpression, initValue)


def _parse_dump_line(line):
    left, right = line.split("=", 1)
    return left.strip(), sympy.sympify(right.strip())


def _dump_to_update_lines(variable):
    replacements = variable.codegen_symbol_replacements()
    lines = []

    for i, line in enumerate(variable.dump().splitlines()[:variable.dim]):
        _, expr = _parse_dump_line(line)
        code = ccode(expr.xreplace(replacements))
        lines.append(f"double tmp{i} = {code};")

    for i in range(variable.dim):
        lines.append(f"{variable.codegen_update_target(i)} = tmp{i};")

    return lines


def generateHeader(variable, outputPath=None):
    if not hasattr(variable, "tanSym"):
        variable.getSymbol("")
    variable.update()

    className = f"OptVar{variable.name}Func"
    outputPath = Path(outputPath or f"hpps/{className}.h")
    updateLines = _dump_to_update_lines(variable)
    updateBody = "\n".join(f"            {line}" for line in updateLines)

    header = f"""#pragma once

#include <cmath>

namespace OPTIMIZE_KEY_LYJ
{{
    class {className}
    {{
    public:
        {className}() {{}}
        ~{className}() {{}}

        static bool update(double *_data, double *_detX)
        {{
{updateBody}
            return true;
        }}
    }};
}}
"""

    outputPath.parent.mkdir(parents=True, exist_ok=True)
    outputPath.write_text(header, encoding="utf-8")
    return outputPath


if __name__ == '__main__':
    pose = symPose3D.Pose3D()
    pose.getSymbol("A")
    pose.update()
    print(f"generate: {generateHeader(pose)}")

    point = symPoint3D.Point3D()
    point.getSymbol("A")
    point.update()
    print(f"generate: {generateHeader(point)}")
