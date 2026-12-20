from sympy import *

def EulerToRot(r, p, w):
    cr = cos(r)
    sr = sin(r)
    cp = cos(p)
    sp = sin(p)
    cw = cos(w)
    sw = sin(w)
    rotate = Matrix([
    [cr * cp,   cr * sp * sw - sr * cw,     cr * sp * cw + sr * sw], 
    [sr * cp,   sr * sp * sw + cr * cw,     sr * sp * cw - cr * sw],
    [-sp,       cp * sw,                    cp * cw]])
    return rotate

def Rt2T(R, t):
    return Matrix([
        [R[0, 0], R[0, 1], R[0, 2], t[0]],
        [R[1, 0], R[1, 1], R[1, 2], t[1]],
        [R[2, 0], R[2, 1], R[2, 2], t[2]],
        [0, 0, 0, 1]
    ])


def rigidInverse(T):
    R = Matrix([
        [T[0, 0], T[0, 1], T[0, 2]],
        [T[1, 0], T[1, 1], T[1, 2]],
        [T[2, 0], T[2, 1], T[2, 2]],
    ])
    t = Matrix([[T[0, 3]], [T[1, 3]], [T[2, 3]]])
    invR = R.transpose()
    invt = -invR * t
    return Rt2T(invR, invt)


class Pose3D:
    def __init__(self):
        self.dim = 12
        self.tanDim = 6
        self.name = "Pose3D"
    
    def getSymbol(self, suf: str):
        # 位姿旋转R + 平移t
        self.RSym = symbols(f'R{suf}:3(0:3)')  # Rxx Rxy Rxz ...
        self.tSym = symbols(f't{suf}:3')       # tx ty tz
        self.dataSym = self.RSym + self.tSym
        # 切空间：r p w x y z
        self.tanSym = symbols(f'r{suf} p{suf} w{suf} x{suf} y{suf} z{suf}')
        return self.RSym, self.tSym, self.tanSym
    
    def getMatrix(self):
        R = Matrix([self.RSym[0:3], self.RSym[3:6], self.RSym[6:9]])
        t = Matrix([[self.tSym[0]],[self.tSym[1]],[self.tSym[2]]])
        self.T = Rt2T(R, t)
        return self.T
    
    def update(self):
        r, p, w, x, y, z = self.tanSym
        dR = EulerToRot(r, p, w)
        dt = Matrix([[x], [y], [z]])
        dT = Rt2T(dR, dt)
        T = self.getMatrix()
        self.finalT = dT * T
        return self.finalT
    
    def dump(self):
        if not hasattr(self, "finalT"):
            self.update()

        entries = [
            (0, 0), (0, 1), (0, 2),
            (1, 0), (1, 1), (1, 2),
            (2, 0), (2, 1), (2, 2),
            (0, 3), (1, 3), (2, 3),
        ]
        lines = []
        for i, j in entries[:self.dim]:
            lines.append(f"finalT{i}{j} = {str(self.finalT[i, j])}")
        return "\n".join(lines)

    @staticmethod
    def _matrix_storage_index(row: int, col: int):
        return row + col * 3

    @classmethod
    def _pose_storage_index(cls, idx: int):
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
        for i, sym in enumerate(self.RSym):
            replacements[sym] = Symbol(f"{dataName}[{self._pose_storage_index(i)}]")
        for i, sym in enumerate(self.tSym):
            replacements[sym] = Symbol(f"{dataName}[{9 + i}]")
        for i, sym in enumerate(self.tanSym[:self.tanDim]):
            replacements[sym] = Symbol(f"{detXName}[{i}]")
        return replacements

    def codegen_update_target(self, idx: int):
        return f"_data[{self._pose_storage_index(idx)}]"



if __name__ == "__main__":
    pose = Pose3D()
    pose.getSymbol("A")
    pose.update()
    print(pose.dump())
