from sympy import *

from variables import symPose3D


class Line3D:
    """Orthonormal 3D line representation with a four-dimensional tangent.

    The stored state is (U, alpha), where U is a 3x3 rotation. The Plucker
    moment and direction are sin(alpha) * U[:, 0] and cos(alpha) * U[:, 1].
    """

    def __init__(self):
        self.dim = 10
        self.tanDim = 4
        self.name = "Line3D"

    def getSymbol(self, suf: str):
        self.USym = symbols(f"U{suf}:3(0:3)")
        self.alphaSym = symbols(f"alpha{suf}")
        self.dataSym = self.USym + (self.alphaSym,)
        self.tanSym = symbols(f"dlr{suf} dlp{suf} dlw{suf} dla{suf}")
        return self.USym, self.alphaSym, self.tanSym

    def getState(self):
        U = Matrix([self.USym[0:3], self.USym[3:6], self.USym[6:9]])
        return U, self.alphaSym

    def update(self):
        dlr, dlp, dlw, dla = self.tanSym
        U, alpha = self.getState()
        self.finalU = symPose3D.EulerToRot(dlr, dlp, dlw) * U
        self.finalAlpha = alpha + dla
        return self.finalU, self.finalAlpha

    def getPlucker(self):
        if not hasattr(self, "finalU"):
            self.update()
        moment = sin(self.finalAlpha) * self.finalU[:, 0]
        direction = cos(self.finalAlpha) * self.finalU[:, 1]
        return moment, direction

    def dump(self):
        if not hasattr(self, "finalU"):
            self.update()

        entries = [
            (0, 0), (0, 1), (0, 2),
            (1, 0), (1, 1), (1, 2),
            (2, 0), (2, 1), (2, 2),
        ]
        lines = [f"finalU{i}{j} = {str(self.finalU[i, j])}" for i, j in entries]
        lines.append(f"finalAlpha = {str(self.finalAlpha)}")
        return "\n".join(lines)

    @staticmethod
    def _matrix_storage_index(row: int, col: int):
        return row + col * 3

    @classmethod
    def _line_storage_index(cls, idx: int):
        entries = [
            (0, 0), (0, 1), (0, 2),
            (1, 0), (1, 1), (1, 2),
            (2, 0), (2, 1), (2, 2),
        ]
        if idx < len(entries):
            row, col = entries[idx]
            return cls._matrix_storage_index(row, col)
        return idx

    def codegen_symbol_replacements(self, dataName="_data", detXName="_detX"):
        replacements = {}
        for i, sym in enumerate(self.USym):
            replacements[sym] = Symbol(f"{dataName}[{self._line_storage_index(i)}]")
        replacements[self.alphaSym] = Symbol(f"{dataName}[9]")
        for i, sym in enumerate(self.tanSym[:self.tanDim]):
            replacements[sym] = Symbol(f"{detXName}[{i}]")
        return replacements

    def codegen_update_target(self, idx: int):
        return f"_data[{self._line_storage_index(idx)}]"


if __name__ == "__main__":
    line = Line3D()
    line.getSymbol("L")
    line.update()
    print(line.dump())
