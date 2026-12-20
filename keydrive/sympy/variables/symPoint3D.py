from sympy import *

class Point3D:
    def __init__(self):
        self.dim = 3
        self.tanDim = 3
        self.name = "Point3D"
    
    def getSymbol(self, suf: str):
        self.PSym = symbols(f'P{suf}:3')
        self.dataSym = self.PSym
        self.tanSym = symbols(f'dX{suf} dY{suf} dZ{suf}')
        return self.PSym, self.tanSym
    
    def getMatrix(self):
        P = Matrix([[self.PSym[0]],[self.PSym[1]],[self.PSym[2]]])
        self.P = P
        return self.P
    
    def update(self):
        dX, dY, dZ = self.tanSym
        dP = Matrix([[dX],[dY],[dZ]])
        P = self.getMatrix()
        self.finalP = P + dP
        return self.finalP
    
    def dump(self):
        if not hasattr(self, "finalP"):
            self.update()

        lines = []
        for i in range(min(self.dim, self.finalP.rows)):
            lines.append(f"finalP{i} = {str(self.finalP[i])}")
        return "\n".join(lines)

    def codegen_symbol_replacements(self, dataName="_data", detXName="_detX"):
        replacements = {}
        for i, sym in enumerate(self.dataSym[:self.dim]):
            replacements[sym] = Symbol(f"{dataName}[{i}]")
        for i, sym in enumerate(self.tanSym[:self.tanDim]):
            replacements[sym] = Symbol(f"{detXName}[{i}]")
        return replacements

    def codegen_update_target(self, idx: int):
        return f"_data[{idx}]"
