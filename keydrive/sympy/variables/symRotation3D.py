from sympy import *

from variables import symPose3D


class Rotation3D:
    def __init__(self):
        self.dim = 9
        self.tanDim = 3
        self.name = "Rotation3D"

    def getSymbol(self, suf: str):
        self.RSym = symbols(f"R{suf}:3(0:3)")
        self.dataSym = self.RSym
        self.tanSym = symbols(f"r{suf} p{suf} w{suf}")
        return self.RSym, self.tanSym

    def getMatrix(self):
        self.R = Matrix([self.RSym[0:3], self.RSym[3:6], self.RSym[6:9]])
        return self.R

    def update(self):
        r, p, w = self.tanSym
        self.finalR = symPose3D.EulerToRot(r, p, w) * self.getMatrix()
        return self.finalR

    def dump(self):
        if not hasattr(self, "finalR"):
            self.update()

        entries = [
            (0, 0), (0, 1), (0, 2),
            (1, 0), (1, 1), (1, 2),
            (2, 0), (2, 1), (2, 2),
        ]
        lines = []
        for i, j in entries[:self.dim]:
            lines.append(f"finalR{i}{j} = {str(self.finalR[i, j])}")
        return "\n".join(lines)

    @staticmethod
    def _matrix_storage_index(row: int, col: int):
        return row + col * 3

    @classmethod
    def _rotation_storage_index(cls, idx: int):
        entries = [
            (0, 0), (0, 1), (0, 2),
            (1, 0), (1, 1), (1, 2),
            (2, 0), (2, 1), (2, 2),
        ]
        row, col = entries[idx]
        return cls._matrix_storage_index(row, col)

    def codegen_symbol_replacements(self, dataName="_data", detXName="_detX"):
        replacements = {}
        for i, sym in enumerate(self.RSym):
            replacements[sym] = Symbol(f"{dataName}[{self._rotation_storage_index(i)}]")
        for i, sym in enumerate(self.tanSym[:self.tanDim]):
            replacements[sym] = Symbol(f"{detXName}[{i}]")
        return replacements

    def codegen_update_target(self, idx: int):
        return f"_data[{self._rotation_storage_index(idx)}]"
