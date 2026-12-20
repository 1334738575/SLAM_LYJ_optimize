from sympy import *


class FisheyeCamera8:
    def __init__(self):
        self.dim = 8
        self.tanDim = 8
        self.name = "FisheyeCamera8"

    def getSymbol(self, suf: str):
        self.camSym = symbols(f"fx{suf} fy{suf} cx{suf} cy{suf} k1{suf} k2{suf} k3{suf} k4{suf}")
        self.dataSym = self.camSym
        self.tanSym = symbols(f"dfx{suf} dfy{suf} dcx{suf} dcy{suf} dk1{suf} dk2{suf} dk3{suf} dk4{suf}")
        return self.camSym, self.tanSym

    def getMatrix(self):
        self.camera = Matrix([[sym] for sym in self.camSym])
        return self.camera

    def update(self):
        camera = self.getMatrix()
        delta = Matrix([[sym] for sym in self.tanSym])
        self.finalCamera = camera + delta
        return self.finalCamera

    def dump(self):
        if not hasattr(self, "finalCamera"):
            self.update()

        lines = []
        for i in range(self.dim):
            lines.append(f"finalCamera{i} = {str(self.finalCamera[i])}")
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
