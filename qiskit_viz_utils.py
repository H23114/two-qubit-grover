"""
qiskit_viz_utils.py
可重複使用的 qiskit 視覺化工具函式。
 
────────────────────────────────────────────
函式分成三類,依用途區分:
 
【第一類:電路結構圖】不執行電路,純粹畫出 gate 排列
    draw_circuit()
 
【第二類:執行電路 / 取得統計結果】不畫圖,只跑模擬拿數字
    get_counts()
 
【第三類:量測結果分布圖】把 counts 畫成長條圖,兩種畫法
    plot_joint()      -> 所有 classical register 一起看的聯合分布
    plot_marginal()    -> 只留你關心的某幾個 bit,其餘邊際化掉
 
用法範例:
    from qiskit_viz_utils import draw_circuit, get_counts, plot_joint, plot_marginal
 
    draw_circuit(qc, "circuit.png")
    counts = get_counts(qc, shots=1024)
    plot_joint(counts, "joint.png")
    plot_marginal(counts, indices=[1], filename="marginal_c1.png")
────────────────────────────────────────────
"""
 
import itertools

from qiskit_aer import AerSimulator
from qiskit.visualization import plot_histogram
from qiskit.result import marginal_counts as _marginal_counts
 
 
# =====================================================================
# 第一類:電路結構圖(不執行,只是把電路長相畫出來)
# 用途:檢查電路邏輯對不對、debug、放進簡報/論文附圖
# =====================================================================
 
def draw_circuit(qc, filename, style="mpl"):
    """
    把電路畫成圖片存檔(不執行電路,純粹畫出 gate 排列)。
 
    參數:
        qc       : QuantumCircuit 物件
        filename : 存檔路徑,例如 "circuit.png"
        style    : 畫圖後端,預設 'mpl'(matplotlib,最常用)。
                   其他選項有 'text'(純文字)、'latex'。
    回傳:
        matplotlib figure 物件
    """
    fig = qc.draw(
        output=style,
        fold=-1,
        justify="left",
        scale=0.65,
    )
    fig.savefig(filename, dpi=150, bbox_inches="tight")
    print(f"[draw_circuit] 電路圖已存到 {filename}")
    return fig
 
 
# =====================================================================
# 第二類:執行電路,取得統計結果(不畫圖)
# 用途:只想先看數字、或同一份 counts 要拿去畫多種圖(joint + marginal)
#       時,避免重複模擬浪費時間
# =====================================================================
 
def get_counts(qc, shots=1024, simulator=None):
    """
    執行電路,回傳量測結果統計字典,不畫任何圖。
 
    參數:
        qc        : QuantumCircuit 物件(電路裡必須有 measure)
        shots     : 重複執行次數,預設 1024
        simulator : 自訂 AerSimulator 實例(例如加了 noise model 的),
                    不指定則使用預設的理想模擬器
    回傳:
        counts (dict): 例如 {'00': 512, '11': 512}
                       若電路有多個 classical register,key 會是空白分隔的
                       字串,例如 {'0 1': 512, ...},規則是「後宣告的暫存器
                       在左邊、先宣告的在右邊」
    """
    sim = simulator if simulator is not None else AerSimulator()
    result = sim.run(qc, shots=shots).result()
    counts = result.get_counts()
    print(f"[get_counts] counts = {counts}")
    return counts
 
 
# =====================================================================
# 第三類:量測結果分布圖
# =====================================================================
 
def plot_joint(counts, filename, title=None):
    """
    畫出「所有 classical register 一起看」的聯合分布長條圖。
 
    適用時機:
        想同時看不同暫存器之間的統計關聯或獨立性,例如 MBQC 電路裡
        中間量測位元(c0)跟最終輸出位元(c1)是否真的統計獨立、
        或是想完整呈現原始 counts、不做任何邊際化。
        對只有單一 classical register 的電路(像 Bell state),
        這就是唯一需要的分布圖。
 
    參數:
        counts   : get_counts() 回傳的統計字典
        filename : 存檔路徑
        title    : 圖表標題,預設 None 交給 qiskit 自動命名
    回傳:
        matplotlib figure 物件
    """
    fig = plot_histogram(counts, title=title)
    fig.savefig(filename, dpi=150, bbox_inches="tight")
    print(f"[plot_joint] 聯合分布圖已存到 {filename}")
    return fig
 
def _fill_zero_outcomes(counts, max_total_bits=10):
    """
    內部輔助函式:把「理論上可能出現、但這次剛好 0 次」的組合也補進字典,
    這樣畫圖時該結果會顯示一根高度 0 的長條,而不是整根消失不見,
    方便你比對「這個結果真的是 0 次」還是「這個結果根本沒被列出來」。
 
    運作方式:從現有 counts 的其中一個 key 反推格式——是單一暫存器的
    flat bit string(例如 '01'),還是多個暫存器用空白分隔(例如 '0 1')。
    再依這個格式窮舉所有可能組合,缺的補 0。
 
    安全機制:如果總 bit 數太多(2^n 組合會爆炸),超過 max_total_bits
    就不補零、直接回傳原始 counts,並印出提醒,避免小電路以外的情境
    產生過量的組合拖慢畫圖。
    """
    if not counts:
        return counts
 
    sample_key = next(iter(counts))
    parts = sample_key.split(" ")
    widths = [len(p) for p in parts]
    total_bits = sum(widths)
 
    if total_bits > max_total_bits:
        print(f"[_fill_zero_outcomes] 總位元數 {total_bits} 超過上限 "
              f"{max_total_bits},略過補零(避免組合數過大)。")
        return counts
 
    per_part_options = [
        [format(i, f"0{w}b") for i in range(2 ** w)] for w in widths
    ]
    all_keys = [" ".join(combo) for combo in itertools.product(*per_part_options)]
 
    filled = {k: 0 for k in all_keys}
    filled.update(counts)
    return filled
 
 
def plot_marginal(counts, indices, filename, title=None, show_all_outcomes=True):
    """
    只保留你關心的某幾個 classical bit,其餘位元邊際化(加總)掉之後畫圖。
 
    適用時機:
        像 MBQC 這種電路,中間量測到的位元(例如 c0)只是協定內部拿來
        決定要不要修正的輔助隨機位元,本身不是你要的答案;真正該呈現
        的統計結果只有最後那個輸出位元(例如 c1)。這個函式對應論文
        圖表常見的「State counts by MSB」畫法——只挑你關心的位元出來看,
        其餘的機率貢獻全部加總進去,而不是分開列出全部組合。
 
    參數:
        counts   : get_counts() 回傳的統計字典
        indices  : 要保留的 bit 位置列表(從右邊數起,索引 0 開始)。
                   規則:第一個宣告的 classical register 是 index 0,
                   第二個宣告的是 index 1,以此類推。
                   例如 c0、c1 分別宣告,要保留 c1 的邊際分布就傳 indices=[1]。
        filename : 存檔路徑
        title    : 圖表標題
    回傳:
        marginal_counts (dict): 邊際化後的統計字典,例如 {'0': 501, '1': 523}
    """
    marg = _marginal_counts(counts, indices=indices)
    data = _fill_zero_outcomes(marg) if show_all_outcomes else marg
    fig = plot_histogram(data, title=title)
    fig.savefig(filename, dpi=150, bbox_inches="tight")
    print(f"[plot_marginal] indices={indices} 邊際分布已存到 {filename}: {marg}")
    return data
 