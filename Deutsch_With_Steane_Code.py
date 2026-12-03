from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, pauli_error


P_X = .003
P_Z = .003

STEANE_CHECKS = (
    (0, 3, 4, 5),
    (1, 3, 5, 6),
    (2, 4, 5, 6),
)
CHECK_MASKS = tuple(sum(1 << i for i in row) for row in STEANE_CHECKS)


def steane_syndrome(word):
    return sum(
        ((word & mask).bit_count() & 1) << k
        for k, mask in enumerate(CHECK_MASKS)
    )


BIT_FOR_SYNDROME = {steane_syndrome(1 << i): i for i in range(7)}


def decode_logical_z(word):
    syndrome = steane_syndrome(word)
    if syndrome:
        word ^= 1 << BIT_FOR_SYNDROME[syndrome]
    return word.bit_count() & 1


def steane_encoder():
    qc = QuantumCircuit(7, name="steane_encode")
    qc.h([0, 1, 2])
    qc.cx(6, 3)
    qc.cx(6, 4)
    for control, row in enumerate(STEANE_CHECKS):
        for target in row:
            if target != control:
                qc.cx(control, target)
    return qc.to_gate()


def prepare_verified_zero(qc, data, verifier, check, encoder):
    qc.append(encoder, list(data))
    qc.append(encoder, list(verifier))
    for d, v in zip(data, verifier):
        qc.cx(d, v)
    qc.measure(verifier, check)


def build_steane_deutsch(f0, f1):
    """Build the encoded Deutsch circuit for f(0)=f0 and f(1)=f1."""
    if f0 not in (0, 1) or f1 not in (0, 1):
        raise ValueError("f0 and f1 must each be 0 or 1.")

    control = QuantumRegister(7, "control")
    target = QuantumRegister(7, "target")
    verifier = QuantumRegister(7, "verifier")
    readout = ClassicalRegister(7, "readout")
    check_control = ClassicalRegister(7, "check_control")
    check_target = ClassicalRegister(7, "check_target")
    qc = QuantumCircuit(
        control, target, verifier,
        readout, check_control, check_target,
        name="steane_deutsch",
    )

    encoder = steane_encoder()
    prepare_verified_zero(qc, control, verifier, check_control, encoder)
    qc.reset(verifier)
    prepare_verified_zero(qc, target, verifier, check_target, encoder)

    # Prepare the logical |+> and |-> states.
    qc.h(control)
    qc.x(target)
    qc.h(target)

    # Transversal oracle: |x, y> -> |x, y XOR f(x)>.
    if f0 ^ f1:
        for c, t in zip(control, target):
            qc.cx(c, t)
    if f0:
        qc.x(target)

    qc.h(control)
    qc.measure(control, readout)
    return qc


def make_noise_model():
    # Independent X and Z flips after each gate on each participating wire.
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


def verified_zero(word):
    return steane_syndrome(word) == 0 and (word.bit_count() & 1) == 0


def run_steane_deutsch(f0, f1, shots=10_000):
    """Count correct and incorrect answers over the requested accepted shots."""
    if shots < 1:
        raise ValueError("shots must be positive.")

    sim = AerSimulator(method="stabilizer", noise_model=make_noise_model())
    circuit = transpile(
        build_steane_deutsch(f0, f1),
        basis_gates=["h", "x", "cx", "reset", "measure"],
        optimization_level=0,
    )

    expected = f0 ^ f1
    correct = incorrect = 0

    while correct + incorrect < shots:
        remaining = shots - correct - incorrect
        counts = sim.run(circuit, shots=remaining).result().get_counts()

        for outcome, count in counts.items():
            # Qiskit displays classical registers in reverse declaration order.
            check_target, check_control, readout = (
                int(bits, 2) for bits in outcome.split()
            )
            if not (verified_zero(check_control) and verified_zero(check_target)):
                continue  # Retry rejected preparations; they are not answers.

            if decode_logical_z(readout) == expected:
                correct += count
            else:
                incorrect += count

    return correct, incorrect


if __name__ == "__main__":
    correct, incorrect = run_steane_deutsch(f0=0, f1=1, shots=100000)
    print(f"Correct outputs:   {correct}")
    print(f"Incorrect outputs: {incorrect}")
