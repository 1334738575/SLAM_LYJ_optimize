from sympy import *


class Translation3D:
    def __init__(self):
        self.dim = 3
        self.tanDim = 3
        self.name = "Translation3D"

    def getSymbol(self, suf: str):
        self.tSym = symbols(f"t{suf}:3")
        self.dataSym = self.tSym
        self.tanSym = symbols(f"dtx{suf} dty{suf} dtz{suf}")
        return self.tSym, self.tanSym

    def getMatrix(self):
        self.t = Matrix([[self.tSym[0]], [self.tSym[1]], [self.tSym[2]]])
        return self.t

    def update(self):
        dtx, dty, dtz = self.tanSym
        self.finalT = self.getMatrix() + Matrix([[dtx], [dty], [dtz]])
        return self.finalT

    def dump(self):
        if not hasattr(self, "finalT"):
            self.update()

        return "\n".join(f"finalT{i} = {str(self.finalT[i])}" for i in range(self.dim))

    def codegen_symbol_replacements(self, dataName="_data", detXName="_detX"):
        replacements = {}
        for i, sym in enumerate(self.dataSym[:self.dim]):
            replacements[sym] = Symbol(f"{dataName}[{i}]")
        for i, sym in enumerate(self.tanSym[:self.tanDim]):
            replacements[sym] = Symbol(f"{detXName}[{i}]")
        return replacements

    def codegen_update_target(self, idx: int):
        return f"_data[{idx}]"
