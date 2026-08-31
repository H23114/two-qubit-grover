# Three-qubit MBQC pattern for implementing a logical T gate
#
# q0: input qubit prepared in an arbitrary state |psi>
# q1, q2: ancillary qubits prepared in the |+> state
#
# 1. Entangle the qubits as a linear cluster:
#       q0 --CZ-- q1 --CZ-- q2
#
# 2. Measure q0 in the X(-pi/4) basis and record the outcome s0.
#    Apply the flow corrections X_q1^s0 and Z_q2^s0.
#
# 3. Measure q1 in the X(0) basis and record the outcome s1.
#    Apply the correction X_q2^s1.
#
# 4. The final state on q2 is
#       Rz(pi/4)|psi> = exp(-i*pi/8) T|psi>,
#    which is equivalent to T|psi> up to a global phase.
#
# The Z_q2^s0 correction may be deferred until after q1
# is measured because it acts on a different qubit.

from numpy import pi
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit_aer import AerSimulator
from qiskit_viz_utils import draw_circuit, get_counts, plot_joint, plot_marginal

qr = QuantumRegister(3, 'q')
cr = ClassicalRegister(3, 'c')
qc = QuantumCircuit(qr, cr)

# initialize
qc.h(0) 
qc.h(1)
qc.h(2)
qc.cz(0, 1)
qc.cz(1, 2)

# measure q0 in X(-π/4)-axis basis
qc.rz(pi/4,0)
qc.h(0)
qc.measure(0, cr[0])

# feedforward: if c0=1, apply X gate to qubit 1
with qc.if_test((cr[0], 1)):
    qc.x(1)

# q1: rotate and measure in X(0)-axis basis
qc.h(1)
qc.measure(1, cr[1])

# feedforward: if c1=1, apply X gate to qubit 2
with qc.if_test((cr[1], 1)):
    qc.x(2)

# feedforward: if c0=1, apply Z gate to qubit 2
with qc.if_test((cr[0], 1)):
    qc.z(2)

# q2: measure in X basis
qc.h(2)
qc.measure(2, cr[2])

# 第一類:畫電路圖
draw_circuit(qc, "Tgate_circuit.png")
 
# 第二類:跑模擬拿 counts(只跑一次,後面兩種圖共用同一份資料)
counts = get_counts(qc, shots=10000)
 
# 第三類:兩種畫法各畫一次
plot_joint(counts, "Tgate_joint.png", title="Joint distribution: c2 & c1 & c0")
plot_marginal(counts, indices=[2], filename="Tgate_result.png",
   title="Marginal distribution: c2 (final output)")