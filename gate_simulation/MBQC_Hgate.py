# input |ψ> ---CZ--- |+>
# measure input qubit in X basis
# output becomes X^s H|ψ>
# apply X correction

from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit_aer import AerSimulator
from qiskit_viz_utils import draw_circuit, get_counts, plot_joint, plot_marginal

qr = QuantumRegister(2, 'q')
c0 = ClassicalRegister(1, 'c0')
c1 = ClassicalRegister(1, 'c1')
qc = QuantumCircuit(qr, c0, c1)

qc.h(1)
qc.cz(0, 1)

qc.h(0)
qc.measure(0, c0)

with qc.if_test((c0, 1)):
    qc.x(1)

qc.measure(1, c1)

# 第一類:畫電路圖
draw_circuit(qc, "Hgate_circuit.png")
 
# 第二類:跑模擬拿 counts(只跑一次,後面兩種圖共用同一份資料)
counts = get_counts(qc, shots=1024)
 
# 第三類:兩種畫法各畫一次
plot_joint(counts, "Hgate_joint.png", title="Joint distribution: c1 & c0")
plot_marginal(counts, indices=[1], filename="Hgate_result.png",
   title="Marginal distribution: c1 (final output)")