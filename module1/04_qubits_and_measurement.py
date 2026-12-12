# ProTechSC Academy · Quantum Computing Course · Module 1, Class 4
# https://www.protechscacademy.com/quantum-computing-course
# TITLE: Qubits and measurement (PennyLane)
# PURPOSE: Prepare a qubit state, compare the Born-rule probabilities with sampled counts.
# FUNCS: qml.RY, qml.probs, qml.counts, qml.set_shots
import pennylane as qml, numpy as np
def show(c): return {str(k): int(v) for k, v in sorted(c.items())}
theta = 2 * np.arccos(np.sqrt(0.8))   # P(0) = 0.8
# STEP 1: Born rule from the state amplitudes
dev = qml.device("default.qubit", wires=1)
@qml.qnode(dev)
def prob():
    qml.RY(theta, 0)
    return qml.probs(wires=0)
print("Step 1: exact probabilities P(0), P(1):", np.round(prob(), 4))
# STEP 2: Repeated measurement (shots) gives a histogram close to the probabilities
devs = qml.device("default.qubit", wires=1, seed=5)
@qml.qnode(devs)
def sample():
    qml.RY(theta, 0)
    return qml.counts()
for shots in (100, 1000, 10000):
    c = show(qml.set_shots(sample, shots=shots)())
    print(f"Step 2: {shots:>5} shots -> {c}  estimated P(0) = {c.get('0', 0) / shots:.3f}")
# STEP 3: Global phase does not change measurement probabilities
@qml.qnode(dev)
def with_phase():
    qml.RY(theta, 0); qml.GlobalPhase(0.7)
    return qml.probs(wires=0)
print("Step 3: with a global phase:", np.round(with_phase(), 4))
assert np.allclose(prob(), [0.8, 0.2])
print("Self-check passed.")

# Expected output (shot counts may differ slightly on your computer):
#   Step 1: exact probabilities P(0), P(1): [0.8 0.2]
#   Step 2:   100 shots -> {'0': 76, '1': 24}  estimated P(0) = 0.760
#   Step 2:  1000 shots -> {'0': 804, '1': 196}  estimated P(0) = 0.804
#   Step 2: 10000 shots -> {'0': 8022, '1': 1978}  estimated P(0) = 0.802
#   Step 3: with a global phase: [0.8 0.2]
#   Self-check passed.
