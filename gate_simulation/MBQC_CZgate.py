# Six-qubit MBQC pattern for implementing a logical CZ gate
#
# q0, q1: input qubits prepared in arbitrary states |psi> and |phi>
# q2, q3, q4, q5: ancillary qubits prepared in the |+> state
#
# 1. Prepare the 2x3 cluster state:
#
#       q0 --CZ-- q2 --CZ-- q4
#                              |
#                              CZ
#                              |
#       q1 --CZ-- q3 --CZ-- q5
#
#    All CZ entangling operations are applied before the measurements.
#    The vertical edge between q4 and q5 implements the logical CZ gate.
#
# 2. Measure q0 in the X(0) basis and record the outcome s0.
#    Its flow corrections are:
#       X_q2^s0 and Z_q4^s0
#
# 3. Measure q2 in the X(0) basis and record the outcome s2.
#    Its flow corrections are:
#       X_q4^s2 and Z_q5^s2
#
# 4. Measure q1 in the X(0) basis and record the outcome s1.
#    Its flow corrections are:
#       X_q3^s1 and Z_q5^s1
#
# 5. Measure q3 in the X(0) basis and record the outcome s3.
#    Its flow corrections are:
#       X_q5^s3 and Z_q4^s3
#
# 6. The final Pauli byproducts on the output qubits are:
#
#       q4: X_q4^s2 Z_q4^(s0 XOR s3)
#       q5: X_q5^s3 Z_q5^(s1 XOR s2)
#
#    Therefore, the required output corrections are:
#
#       q4: Z_q4^(s0 XOR s3) X_q4^s2
#       q5: Z_q5^(s1 XOR s2) X_q5^s3
#
# 7. After applying the corrections, the output state on q4 and q5 is:
#
#       CZ(|psi>_q4 tensor |phi>_q5)
#
#    up to an irrelevant global phase.
#
# The cross-row Z corrections arise from Pauli propagation through CZ:
#
#       CZ(X tensor I) = (X tensor Z)CZ
#       CZ(I tensor X) = (Z tensor X)CZ
#
# Thus, the outcome s2 produces a Z correction on q5, while the
# outcome s3 produces a Z correction on q4.

from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit_aer import AerSimulator
from qiskit_viz_utils import draw_circuit, get_counts, plot_joint, plot_marginal

qr = QuantumRegister(6, 'q')
cr = ClassicalRegister(6, 'c')
qc = QuantumCircuit(qr, cr)

# initialize 2x3 cluster state
qc.x(0)
qc.h(1)
qc.h(2)
qc.h(3)
qc.h(4)
qc.h(5)

qc.cz(0, 2)
qc.cz(1, 3)
qc.cz(2, 4)
qc.cz(3, 5)
qc.cz(4, 5)
qc.barrier()

# measure row1 q0 & q2 in X(0)-axis basis
qc.h(0)
qc.measure(0, cr[0])
# feedforward: if c0=1, apply X gate to qubit 2
with qc.if_test((cr[0], 1)):
    qc.x(2)
qc.h(2)
qc.measure(2, cr[2])
qc.barrier()

# measure row2 q1 & q3 in X(0)-axis basis
qc.h(1)
qc.measure(1, cr[1])
# feedforward: if c1=1, apply X gate to qubit 3
with qc.if_test((cr[1], 1)):
    qc.x(3)
qc.h(3)
qc.measure(3, cr[3])
qc.barrier()

# q4: feedforward and measure in Z basis
with qc.if_test((cr[2], 1)):
    qc.x(4)
with qc.if_test((cr[0], 1)):
    qc.z(4)
with qc.if_test((cr[3], 1)):
    qc.z(4)
qc.measure(4, cr[4])
qc.barrier()

# q5: feedforward and measure in X basis
with qc.if_test((cr[3], 1)):
    qc.x(5)
with qc.if_test((cr[1], 1)):
    qc.z(5)
with qc.if_test((cr[2], 1)):
    qc.z(5)
qc.h(5)
qc.measure(5, cr[5])

# 第一類:畫電路圖
draw_circuit(qc, "CZgate_circuit.png")
 
# 第二類:跑模擬拿 counts(只跑一次,後面兩種圖共用同一份資料)
counts = get_counts(qc, shots=1024)
 
# 第三類:兩種畫法各畫一次
plot_joint(counts, "CZgate_joint.png", title="Joint distribution: c5 - C0")
plot_marginal(counts, indices=[4,5], filename="CZgate_result.png",
   title="Marginal distribution: c5 & c4 (final output)")