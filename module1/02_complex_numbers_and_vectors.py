# ProTechSC Academy · Quantum Computing Course · Module 1, Class 2
# https://www.protechscacademy.com/quantum-computing-course
# TITLE: Complex numbers and vectors (PennyLane)
# PURPOSE: Use complex numbers and state vectors directly from PennyLane circuits with qml.state().
# FUNCS: qml.state, qml.RY, qml.PhaseShift, numpy complex arithmetic
import pennylane as qml, numpy as np
# STEP 1: Complex arithmetic, conjugate and modulus
z = 3 + 4j
print("Step 1: z =", z, " conjugate =", np.conj(z), " |z| =", abs(z), " |z|^2 =", abs(z) ** 2)
# STEP 2: Euler form e^{i theta} = cos(theta) + i sin(theta)
t = np.pi / 3
print("Step 2: e^{i pi/3} =", np.round(np.exp(1j * t), 4), " = cos + i sin:", np.isclose(np.exp(1j * t), np.cos(t) + 1j * np.sin(t)))
# STEP 3: A state vector from a circuit has complex amplitudes
dev = qml.device("default.qubit", wires=1)
@qml.qnode(dev)
def psi(theta, phi):
    qml.RY(theta, 0); qml.PhaseShift(phi, 0)
    return qml.state()
v = psi(np.pi / 2, np.pi / 4)
print("Step 3: state amplitudes:", np.round(v, 4))
# STEP 4: Norm and inner product of state vectors
w = psi(np.pi / 2, 0.0)
print("Step 4: norm =", round(float(np.linalg.norm(v)), 6), " <w|v> =", np.round(np.vdot(w, v), 4))
assert np.isclose(np.linalg.norm(v), 1)
print("Self-check passed.")

# Expected output (shot counts may differ slightly on your computer):
#   Step 1: z = (3+4j)  conjugate = (3-4j)  |z| = 5.0  |z|^2 = 25.0
#   Step 2: e^{i pi/3} = (0.5+0.866j)  = cos + i sin: True
#   Step 3: state amplitudes: [0.7071+0.j  0.5   +0.5j]
#   Step 4: norm = 1.0  <w|v> = (0.8536+0.3536j)
#   Self-check passed.
