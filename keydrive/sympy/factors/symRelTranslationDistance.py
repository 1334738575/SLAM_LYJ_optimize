import sys
from pathlib import Path

from sympy import *

sys.path.append(str(Path(__file__).resolve().parents[1]))

from variables import symTranslation3D


class RelTranslationDistance:
    def __init__(self, translationI=None, translationJ=None):
        self.errDim = 1
        self.name = "RelTranslationDistance"
        self.translationI = translationI if translationI is not None else symTranslation3D.Translation3D()
        self.translationJ = translationJ if translationJ is not None else symTranslation3D.Translation3D()

    def getSymbol(self, suf: str):
        self.rISym = symbols(f"RI{suf}:3(0:3)")
        self.rJSym = symbols(f"RJ{suf}:3(0:3)")
        self.distanceSym = symbols(f"distance{suf}")
        self.paramSym = self.rISym + self.rJSym + (self.distanceSym,)
        if not hasattr(self.translationI, "tanSym"):
            self.translationI.getSymbol(f"I{suf}")
        if not hasattr(self.translationJ, "tanSym"):
            self.translationJ.getSymbol(f"J{suf}")
        return self.paramSym

    def calErrAndJac(self):
        if not hasattr(self, "rISym"):
            self.getSymbol("")

        ti = self.translationI.update()
        tj = self.translationJ.update()
        ri = Matrix([self.rISym[0:3], self.rISym[3:6], self.rISym[6:9]])
        rj = Matrix([self.rJSym[0:3], self.rJSym[3:6], self.rJSym[6:9]])

        oij = ri.transpose() * ti - rj.transpose() * tj
        oijNorm = sqrt(oij.dot(oij))
        self.err = Matrix([oijNorm - self.distanceSym])
        return self.err

    def dump(self):
        if not hasattr(self, "err"):
            self.calErrAndJac()

        initValue = {
            sym: 0
            for sym in list(self.translationI.tanSym[:self.translationI.tanDim])
            + list(self.translationJ.tanSym[:self.translationJ.tanDim])
        }
        lines = []
        for i in range(self.errDim):
            lines.append(f"err{i} = {str(self.err[i].subs(initValue))}")
        for i in range(self.errDim):
            for j, sym in enumerate(self.translationI.tanSym[:self.translationI.tanDim]):
                jac = diff(self.err[i], sym).subs(initValue)
                lines.append(f"jac_e_{i}_I_{j} = {str(jac)}")
            for j, sym in enumerate(self.translationJ.tanSym[:self.translationJ.tanDim]):
                jac = diff(self.err[i], sym).subs(initValue)
                lines.append(f"jac_e_{i}_J_{j} = {str(jac)}")
        return "\n".join(lines)

    def codegen_symbol_replacements(self):
        replacements = {}
        for i, sym in enumerate(self.translationI.dataSym[:self.translationI.dim]):
            replacements[sym] = Symbol(f"translationIData[{i}]")
        for i, sym in enumerate(self.translationJ.dataSym[:self.translationJ.dim]):
            replacements[sym] = Symbol(f"translationJData[{i}]")
        for i, sym in enumerate(self.translationI.tanSym[:self.translationI.tanDim]):
            replacements[sym] = Symbol(f"detTranslationI[{i}]")
        for i, sym in enumerate(self.translationJ.tanSym[:self.translationJ.tanDim]):
            replacements[sym] = Symbol(f"detTranslationJ[{i}]")
        for i, sym in enumerate(self.rISym):
            replacements[sym] = Symbol(f"rotationIData[{i}]")
        for i, sym in enumerate(self.rJSym):
            replacements[sym] = Symbol(f"rotationJData[{i}]")
        replacements[self.distanceSym] = Symbol("distance")
        return replacements

    def codegen_target(self, left: str):
        parts = left.split("_")
        if left.startswith("err"):
            return f"err[{left[3:]}]"
        if len(parts) == 5 and parts[0] == "jac" and parts[1] == "e" and parts[3] == "I":
            return f"jacTranslationI[{int(parts[2])} * {self.translationI.tanDim} + {int(parts[4])}]"
        if len(parts) == 5 and parts[0] == "jac" and parts[1] == "e" and parts[3] == "J":
            return f"jacTranslationJ[{int(parts[2])} * {self.translationJ.tanDim} + {int(parts[4])}]"
        raise ValueError(f"Unsupported dump left value: {left}")

    def codegen_function_args(self):
        return [
            "const double *translationIData",
            "const double *translationJData",
            "const double *rotationIData",
            "const double *rotationJData",
            "const double &distance",
            "double *err",
            "double *jacTranslationI",
            "double *jacTranslationJ",
        ]
