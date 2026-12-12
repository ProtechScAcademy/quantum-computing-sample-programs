# ProTechSC Academy · Quantum Computing Course · Module 1, Class 1
# https://www.protechscacademy.com/quantum-computing-course
# TITLE: From classical information to quantum information (PennyLane)
# PURPOSE: Compare a classical bit, a reversible classical gate and a qubit in superposition, using PennyLane circuits.
# FUNCS: qml.device, qml.qnode, qml.PauliX, qml.Hadamard, qml.Toffoli, qml.probs, qml.counts
import pennylane as qml
def show(c): return {str(k): int(v) for k, v in sorted(c.items())}
# STEP 1: A classical bit as a qubit that is only ever 0 or 1
dev = qml.device("default.qubit", wires=1)
@qml.qnode(dev)
def bit(x):
    if x: qml.PauliX(0)
    return qml.probs(wires=0)
print("Step 1: bit 0 ->", bit(0).round(3), " bit 1 ->", bit(1).round(3))
# STEP 2: A reversible half-adder: sum = a XOR b, carry = a AND b (Toffoli + CNOT)
dev3 = qml.device("default.qubit", wires=4)
@qml.qnode(dev3)
def half_adder(a, b):
    if a: qml.PauliX(0)
    if b: qml.PauliX(1)
    qml.Toffoli(wires=[0, 1, 3]); qml.CNOT(wires=[0, 2]); qml.CNOT(wires=[1, 2])
    return qml.probs(wires=[2, 3])
for a in (0, 1):
    for b in (0, 1):
        k = int(half_adder(a, b).argmax())
        print(f"Step 2: a={a} b={b} -> sum={k >> 1} carry={k & 1}")
# STEP 3: Superposition: a Hadamard gives 0 and 1 with equal probability
devs = qml.device("default.qubit", wires=1, seed=11)
@qml.set_shots(1000)
@qml.qnode(devs)
def plus():
    qml.Hadamard(0)
    return qml.counts()
print("Step 3: superposition counts (1000 shots):", show(plus()))
# STEP 4: Interference: H followed by H returns to 0 with certainty
@qml.qnode(dev)
def hh():
    qml.Hadamard(0); qml.Hadamard(0)
    return qml.probs(wires=0)
print("Step 4: H then H probabilities:", hh().round(3))
assert abs(hh()[0] - 1) < 1e-9
print("Self-check passed.")

# Expected output (shot counts may differ slightly on your computer):
#   Step 1: bit 0 -> [1. 0.]  bit 1 -> [0. 1.]
#   Step 2: a=0 b=0 -> sum=0 carry=0
#   Step 2: a=0 b=1 -> sum=1 carry=0
#   Step 2: a=1 b=0 -> sum=1 carry=0
#   Step 2: a=1 b=1 -> sum=0 carry=1
#   Step 3: superposition counts (1000 shots): {'0': 520, '1': 480}
#   Step 4: H then H probabilities: [1. 0.]
#   Self-check passed.
