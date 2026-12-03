from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, pauli_error


P_X = 0.003
P_Z = 0.003
SHOTS = 10_000


def make_noise_model():
    # Independent X and Z flips after each gate on each participating qubit.
    wire_error = pauli_error([
        ("I", (1 - P_X) * (1 - P_Z)),
        ("X", P_X * (1 - P_Z)),
        ("Z", (1 - P_X) * P_Z),
        ("Y", P_X * P_Z),
    ])

    noise = NoiseModel()
    noise.add_all_qubit_quantum_error(wire_error, ["h", "x"])
    noise.add_all_qubit_quantum_error(wire_error.tensor(wire_error), "cx")
    return noise


def build_deutsch(f0, f1):
    """Build the two-qubit Deutsch circuit for f(0)=f0 and f(1)=f1."""
    if f0 not in (0, 1) or f1 not in (0, 1):
        raise ValueError("f0 and f1 must each be 0 or 1.")

    qc = QuantumCircuit(2, 1, name="deutsch")

    # Prepare |+> on the input qubit and |-> on the target qubit.
    qc.h(0)
    qc.x(1)
    qc.h(1)

    # Oracle: |x, y> -> |x, y XOR f(x)>.
    if f0 ^ f1:
        qc.cx(0, 1)
    if f0:
        qc.x(1)

    qc.h(0)
    qc.measure(0, 0)
    return qc


def run_deutsch(f0, f1, shots=SHOTS):
    sim = AerSimulator(method="stabilizer", noise_model=make_noise_model())
    circuit = transpile(
        build_deutsch(f0, f1),
        basis_gates=["h", "x", "cx", "measure"],
        optimization_level=0,
    )
    counts = sim.run(circuit, shots=shots).result().get_counts()

    # Deutsch returns 0 for a constant function and 1 for a balanced function.
    expected = f0 ^ f1
    correct = counts.get(str(expected), 0)
    incorrect = counts.get(str(expected ^ 1), 0)
    return correct, incorrect


if __name__ == "__main__":
    correct, incorrect = run_deutsch(f0=0, f1=1, shots=100000)
    print(f"Correct outputs:   {correct}")
    print(f"Incorrect outputs: {incorrect}")
