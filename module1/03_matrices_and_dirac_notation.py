# ProTechSC Academy · Quantum Computing Course · Module 1, Class 3
# https://www.protechscacademy.com/quantum-computing-course
# TITLE: Matrices and Dirac notation (PennyLane)
# PURPOSE: Read gate matrices from PennyLane, check unitarity and apply them to kets.
# FUNCS: qml.matrix, qml.Hadamard, qml.PauliX, qml.PauliZ, qml.state
import pennylane as qml, numpy as np
# STEP 1: Gate matrices from PennyLane
for g in (qml.PauliX(0), qml.PauliZ(0), qml.Hadamard(0)):
    print("Step 1:", g.name, np.round(qml.matrix(g), 3).tolist())
# STEP 2: Unitarity check U^dagger U = I
H = qml.matrix(qml.Hadamard(0))
print("Step 2: H is unitary:", np.allclose(H.conj().T @ H, np.eye(2)))
# STEP 3: Kets |0>, |1> and H|0> = |+>
ket0 = np.array([1, 0]); plus = H @ ket0
print("Step 3: H|0> =", np.round(plus, 4))
# STEP 4: Bra-ket <+|Z|+> as an expectation value, by hand and by PennyLane
Z = qml.matrix(qml.PauliZ(0))
dev = qml.device("default.qubit", wires=1)
@qml.qnode(dev)
def ez():
    qml.Hadamard(0)
    return qml.expval(qml.PauliZ(0))
print("Step 4: <+|Z|+> by hand =", round(float(np.real(plus.conj() @ Z @ plus)), 6), " PennyLane =", round(float(ez()), 6))
# STEP 5: Tensor (Kronecker) product of two kets
print("Step 5: |0> (x) |+> =", np.round(np.kron(ket0, plus), 4))
assert np.isclose(ez(), 0)
print("Self-check passed.")

# Expected output (shot counts may differ slightly on your computer):
#   Step 1: PauliX [[0, 1], [1, 0]]
#   Step 1: PauliZ [[1, 0], [0, -1]]
#   Step 1: Hadamard [[0.707, 0.707], [0.707, -0.707]]
#   Step 2: H is unitary: True
#   Step 3: H|0> = [0.7071 0.7071]
#   Step 4: <+|Z|+> by hand = 0.0  PennyLane = 0.0
#   Step 5: |0> (x) |+> = [0.7071 0.7071 0.     0.    ]
#   Self-check passed.
