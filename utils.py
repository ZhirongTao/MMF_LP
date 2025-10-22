import numpy as np
from math import sqrt
from scipy import special as sp
from scipy.optimize import brentq
import os

# ---------- 基本量 ----------
def v_number(n1, n2, a, lam):
    k0 = 2*np.pi/lam
    NA = np.sqrt(max(n1*n1 - n2*n2, 0.0))
    V  = k0*a*NA
    return V, k0, NA

# ---------- 正确的特征方程 ----------
def K_ratio_stable(l, w):
    # 对高阶/小 w 时用 kve 防溢出
    if w <= 1e-8 or l >= 2:
        return w / (2.0*(l-1))  # 小w解析近似
    # kve: e^x * K_v(x)，比值可稳定相消指数
    return sp.kve(l-1, w) / sp.kve(l, w)

def f_char(u, l, V):
    if not (0.0 < u < V):
        return np.nan
    w = sqrt(V*V - u*u)
    if l == 0:
        # u J1/J0 + w K1/K0 = 0
        Jratio = sp.jv(1, u) / sp.jv(0, u)
        Kratio = sp.kve(1, w) / sp.kve(0, w)   # 用kve稳定
        return u*Jratio + w*Kratio
    else:
        # u J_{l-1}/J_l + w K_{l-1}/K_l = 0
        Jratio = sp.jv(l-1, u) / sp.jv(l, u)
        Kratio = K_ratio_stable(l, w)          # 稳定版
        return u*Jratio + w*Kratio

# ---------- 给定 l：在相邻奇点之间搜根 ----------
def safe_f(u, l, V, eps=1e-12):
    # 在奇点附近微小偏移，避免 J_l(u)=0 或 K_l(w)=0 数值不稳
    u = float(u)
    if not (0.0 < u < V):
        return np.nan
    return f_char(u, l, V)

def bracket_in_interval(a, b, l, V, base_splits=32, max_splits=256):
    """
    在 (a,b) 内细分查找变号区间；找到就返回一个 (x_left, x_right) 括号。
    """
    splits = base_splits
    while splits <= max_splits:
        xs = np.linspace(a, b, splits + 1)
        fs = []
        ok = []
        for x in xs:
            fx = safe_f(x, l, V)
            fs.append(fx)
            ok.append(np.isfinite(fx))
        for i in range(splits):
            if ok[i] and ok[i+1]:
                if fs[i] == 0.0:
                    # 正好踩在根上，构造一个很小的括号
                    left  = max(a, xs[i]  - 1e-9)
                    right = min(b, xs[i]  + 1e-9)
                    if left < right:
                        return (left, right)
                if fs[i] * fs[i+1] < 0:
                    return (xs[i], xs[i+1])
        # 没找到就加密
        splits *= 2
    return None

def solve_roots_for_l(V, l):
    """
    稳健找根：对 l=0 用 J0 的零点分段；对 l>=1 用 J_l 的零点分段。
    在每个分段内自适应细分，寻找内部变号；最后用 brentq 收敛。
    """
    roots = []
    eps = 1e-9
    z_order = 0 if l == 0 else l
    n_guess = int(np.ceil(V/np.pi)) + 8         # 足够覆盖到 > V
    z = sp.jn_zeros(z_order, n_guess)           # 单调递增的零点
    pts = np.concatenate(([0.0], z, [V]))       # [0, z1, z2, ..., V]

    for i in range(len(pts) - 1):
        a, b = pts[i] + eps, pts[i+1] - eps
        if not (a < b):
            continue
        if b > V - eps:
            b = V - eps
            if not (a < b):
                continue

        # 先尝试端点变号
        fa = safe_f(a, l, V); fb = safe_f(b, l, V)
        if np.isfinite(fa) and np.isfinite(fb) and fa * fb < 0:
            u = brentq(lambda x: f_char(x, l, V), a, b, xtol=1e-12, rtol=1e-12, maxiter=100)
            roots.append(u)
            continue

        # 端点同号 → 自适应细分找内部变号
        bracket = bracket_in_interval(a, b, l, V)
        if bracket is not None:
            left, right = bracket
            try:
                u = brentq(lambda x: f_char(x, l, V), left, right, xtol=1e-12, rtol=1e-12, maxiter=100)
                roots.append(u)
            except Exception:
                # 极端情况下再轻微扩张括号重试
                left2  = max(a, left  - 1e-8)
                right2 = min(b, right + 1e-8)
                try:
                    u = brentq(lambda x: f_char(x, l, V), left2, right2, xtol=1e-12, rtol=1e-12, maxiter=120)
                    roots.append(u)
                except Exception:
                    pass

    return roots

# ---------- 从 u 反算 beta, neff ----------
def u_to_beta_neff(u, n1, a, k0):
    beta = sqrt((k0*n1)**2 - (u/a)**2)
    neff = beta/k0
    return beta, neff

# ---------- 构造径向场（未归一化） ----------
def radial_field(l, u, V, a):
    w = sqrt(V*V - u*u)
    A = sp.jv(l, u)/sp.kv(l, w)  # 连续条件给的比例系数
    def R(r):
        r = np.asarray(r)
        x_core = (u/a)*r
        x_clad = (w/a)*r
        out = np.empty_like(r, dtype=float)
        core_mask = (r <= a)
        out[core_mask] = sp.jv(l, x_core[core_mask])
        out[~core_mask] = A * sp.kv(l, x_clad[~core_mask])
        return out
    return R



# ---------- 主入口：计算并返回所有 LP_{l m} ----------

def compute_lmax_from_V(V, l_cap=2000):
    l = 0
    while l <= l_cap:
        j11 = sp.jn_zeros(l, 1)[0]  # j_{l,1}
        if j11 >= V:
            return max(0, l-1)      # 上一个 l 仍有模式
        l += 1
    return l_cap  # 极端兜底

def compute_lp_modes(n1, n2, a, lam, l_max=None):
    V, k0, NA = v_number(n1, n2, a, lam)
    if l_max is None:
        # 经验上限：角向最大阶 ~ 2V/pi
        l_max = compute_lmax_from_V(V)
    modes = []
    for l in range(l_max+1):
        roots = solve_roots_for_l(V, l)
        for m, u in enumerate(roots, start=1):
            beta, neff = u_to_beta_neff(u, n1, a, k0)
            w = sqrt(V*V - u*u)
            modes.append({
                "mode": f"LP_{l},{m}",
                "l": l, "m": m, "u": u, "w": w,
                "beta": beta, "neff": neff
            })
    return {"V": V, "NA": NA, "k0": k0, "modes": modes}



# ---------- 示例 ----------
if __name__ == "__main__":
    n1 = 1.482
    n2 = 1.477
    a  = 25        # 25 µm
    lam= 850.0e-3       # 850 nm

    out = compute_lp_modes(n1,n2,a,lam, l_max=None)
    print(f"V={out['V']:.3f}, NA={out['NA']:.6f}, k0={out['k0']:.3e}")
    print(f"总模式（LP 计数）: {len(out['modes'])}")
    for idx, rec in enumerate(out["modes"], start=1):
        print(f"{idx}) {rec['mode']:>7s}  "
            f"u={rec['u']:.4f}  w={rec['w']:.4f}  n_eff={rec['neff']:.6f}")
        
# ---------- 二维化 ----------

# --- 角向基：r=0 -> cos, r=1 -> sin；l=0 只有 r=0 ---
def angular_real(l, phi, r):
    if l == 0:
        return np.ones_like(phi)
    arg = l * phi
    if r == 0:
        return np.cos(arg)
    elif r == 1:
        return np.sin(arg)
    else:
        raise ValueError("r must be 0 (cos) or 1 (sin)")

# --- 生成单个模式（含简并）的二维实电场 ---
def mode_field_2d_real(l, u, V, a, grid=401, span=2.0, r=0):
    """
    返回 (xs, ys, E)；E 为实数二维数组，带符号。
    r: 0 -> cos(lφ), 1 -> sin(lφ)；当 l=0 时 r 忽略（仅 cos）。
    """
    R = radial_field(l, u, V, a)   # 你已有：径向实函数
    L = span * a
    xs = np.linspace(-L, L, grid)
    ys = np.linspace(-L, L, grid)
    X, Y = np.meshgrid(xs, ys, indexing='xy')
    rpolar = np.hypot(X, Y)
    phi = np.arctan2(Y, X)
    ang = angular_real(l, phi, r if l>0 else 0)  # l=0 只取常数角向
    E = R(rpolar) * ang
    return xs, ys, E

# --- 批量生成：把所有模式及其旋转简并补齐，并堆叠成 (n_all, G, G) ---
def build_real_modE_all(out, a, grid=401, span=2.0, normalize=False, dtype=np.float64):
    """
    输入：
        out: compute_lp_modes(...) 的输出（包含 V 与 modes 列表）
        a:   纤芯半径（米）
        grid, span: 网格与视窗，范围为 [-span*a, +span*a]
        normalize: 若 True，把每个 E 的 ∫|E|^2 归一到 1（在当前窗口内）
    输出：
        E_all: (n_all, grid, grid) 的实数数组（dtype 可选）
        meta:   结构化数组，字段 (idx, l, m, r, neff, u, w)
        xs, ys: 网格轴
    顺序规则：
        对每个 (l, m)：
          - 若 l==0：只生成 r=0（cos），计 1 张；
          - 若 l>=1：依次 r=0（cos）、r=1（sin），计 2 张。
    """
    V = out['V']
    entries = []
    # 先一次生成，存入 list，最后一次性堆叠成数组，避免预估 n_all
    E_list = []
    xs = ys = None

    for rec in out["modes"]:
        l, m, u, neff = rec["l"], rec["m"], rec["u"], rec["neff"]
        w = rec["w"]
        if l == 0:
            # 只有 r=0
            xs_, ys_, E = mode_field_2d_real(l, u, V, a, grid=grid, span=span, r=0)
            if normalize:
                dx = xs_[1]-xs_[0]; dy = ys_[1]-ys_[0]
                power = np.sum(E*E) * dx * dy
                if power > 0:
                    E = E / np.sqrt(power)
            if xs is None: xs, ys = xs_, ys_
            E_list.append(E.astype(dtype, copy=False))
            entries.append((len(E_list)-1, l, m, 0, neff, u, w))
        else:
            # r=0 (cos), r=1 (sin)
            for rdeg in (0, 1):
                xs_, ys_, E = mode_field_2d_real(l, u, V, a, grid=grid, span=span, r=rdeg)
                if normalize:
                    dx = xs_[1]-xs_[0]; dy = ys_[1]-ys_[0]
                    power = np.sum(E*E) * dx * dy
                    if power > 0:
                        E = E / np.sqrt(power)
                if xs is None: xs, ys = xs_, ys_
                E_list.append(E.astype(dtype, copy=False))
                entries.append((len(E_list)-1, l, m, rdeg, neff, u, w))

    # 堆叠
    E_all = np.stack(E_list, axis=0)  # (n_all, grid, grid)

    # 元数据表（结构化数组）
    meta_dtype = np.dtype([
        ('idx',  np.int32),
        ('l',    np.int32),
        ('m',    np.int32),
        ('r',    np.int32),     # 0=cos, 1=sin（l=0 仅 r=0）
        ('n_eff',np.float64),
        ('u',    np.float64),
        ('w',    np.float64),
    ])
    meta = np.array(entries, dtype=meta_dtype)

    return E_all, meta, xs, ys

def save_mode_bank(E_bank, meta, xs, ys, save_dir=".", prefix="modes"):
    """
    保存模式库为 .npz 文件，文件名自动包含 grid_size 与 span。
    """
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    grid = len(xs)
    L = (xs[-1] - xs[0]) / 2
    span_ratio = L / (np.max(xs) - np.min(xs)) if np.max(xs) - np.min(xs)  > 0 else 1.0
    n_all = E_bank.shape[0]

    filename = f"{prefix}_n{n_all}_grid{grid}_span{span_ratio:.2f}.npz"
    filepath = os.path.join(save_dir, filename)
    np.savez_compressed(filepath, E_bank=E_bank, meta=meta, xs=xs, ys=ys)
    print(f"✅ 已保存至: {filepath}")
    print(f"   包含 {n_all} 个模式, grid={grid} × {grid}")
    return filepath


def load_mode_bank(filepath):
    """
    从 .npz 文件读取模式库。
    返回 (E_bank, meta, xs, ys)。
    """
    data = np.load(filepath, allow_pickle=True)
    E_bank = data["E_bank"]
    meta = data["meta"]
    xs = data["xs"]
    ys = data["ys"]
    print(f"📂 已加载: {filepath}")
    print(f"   模式总数={E_bank.shape[0]}, 网格={len(xs)}×{len(ys)}")
    return E_bank, meta, xs, ys

# ---------- Coupling ----------

def rect_int2(A, xs, ys):
    dx = xs[1]-xs[0]; dy = ys[1]-ys[0]
    return np.sum(A) * dx * dy

def overlap(E_mode, E_in, xs, ys):
    # 复内积 <mode | in>
    dx = xs[1]-xs[0]; dy = ys[1]-ys[0]
    return np.sum(np.conj(E_mode) * E_in) * dx * dy

def power(E, xs, ys):
    return rect_int2(np.abs(E)**2, xs, ys)

def combine_pair_to_Eplus(S_cos, S_sin, P_cos, P_sin):
    """
    从 cos/sin 的重叠积分得到 E_+ 的复系数：
    C_+ = <E_+|Ein> / <E_+|E_+>，其中 <E_+|Ein> = S_cos - i S_sin，
    而 <E_+|E_+> = P_cos + P_sin（交叉项为 0）。
    """
    return (S_cos - 1j*S_sin) / (P_cos + P_sin)



def project_onto_modes(E_in, E_bank, meta, xs, ys):
    """
    返回：
      per_idx: 每个 n_all 索引的复系数/强度/相位（对应 cos 或 sin）
      per_pair: 每个 (l,m) 的复系数/强度/相位（对应 E_+ = cos + i sin）
    """
    Pin = power(E_in, xs, ys)

    # 1) 逐个 n_all（cos/sin 实基）系数： C_i = <E_i | E_in> / <E_i|E_i>
    per_idx_dtype = np.dtype([
        ('idx', np.int32), ('l', np.int32), ('m', np.int32), ('r', np.int32),
        ('neff', np.float64), ('C', np.complex128), ('amp', np.float64), ('phase', np.float64),
        ('eta', np.float64)  # 耦合效率，使用该基的功率定义
    ])
    per_idx = np.zeros(E_bank.shape[0], dtype=per_idx_dtype)

    P_modes = np.zeros(E_bank.shape[0], dtype=np.float64)  # 保存每个基的功率以便后用
    S_modes = np.zeros(E_bank.shape[0], dtype=np.complex128)  # <Ei|Ein>

    for i in range(E_bank.shape[0]):
        Ei = E_bank[i].astype(np.complex128)
        Pi = power(Ei, xs, ys)
        Si = overlap(Ei, E_in, xs, ys)
        Ci = Si / Pi
        per_idx[i] = (i, meta[i]['l'], meta[i]['m'], meta[i]['r'], meta[i]['n_eff'],
                      Ci, np.abs(Ci), np.angle(Ci), (np.abs(Si)**2)/(Pi*Pin))
        P_modes[i] = Pi
        S_modes[i] = Si

    # 2) 聚合到 (l,m) 对：计算 C_+（对应 e^{+i l φ}）
    # 对 l=0：只有 r=0；对 l>=1：找到该 (l,m) 的 r=0(cos) 与 r=1(sin)
    # 结果给出 amplitude = |C_+|，phase = arg(C_+)，并附带效率（相对输入功率）
    # 注：E_+ 的效率：eta_pair = |<E_+|Ein>|^2 / ( <E_+|E_+> * Pin )
    pair_rows = []
    # 先按 (l,m) 分组
    from collections import defaultdict
    groups = defaultdict(list)
    for i in range(E_bank.shape[0]):
        key = (int(meta[i]['l']), int(meta[i]['m']))
        groups[key].append(i)

    for (l, m), idxs in sorted(groups.items()):
        if l == 0:
            # 只有 r=0
            i0 = [i for i in idxs if meta[i]['r']==0][0]
            S0, P0 = S_modes[i0], P_modes[i0]
            Cplus = S0 / P0
            num = np.abs(S0)**2
            den = P0 * Pin
            eta = num / den
            pair_rows.append((l, m, 0, meta[i0]['n_eff'], Cplus, np.abs(Cplus), np.angle(Cplus), eta))
        else:
            # 找 cos/sin
            i_cos = [i for i in idxs if meta[i]['r']==0]
            i_sin = [i for i in idxs if meta[i]['r']==1]
            if len(i_cos)==0 or len(i_sin)==0:
                # 若缺一张，跳过或只按已有的做近似
                continue
            i0, i1 = i_cos[0], i_sin[0]
            Sc, Pc = S_modes[i0], P_modes[i0]
            Ss, Ps = S_modes[i1], P_modes[i1]
            Cplus = combine_pair_to_Eplus(Sc, Ss, Pc, Ps)  # 复系数
            # E_+ 的效率
            num = np.abs(Sc - 1j*Ss)**2
            den = (Pc + Ps) * Pin
            eta = num / den
            pair_rows.append((l, m, 1, meta[i0]['n_eff'], Cplus, np.abs(Cplus), np.angle(Cplus), eta))

    per_pair_dtype = np.dtype([
        ('l', np.int32), ('m', np.int32), ('rpair', np.int32),   # rpair: 0=l=0单一；1=E_+（cos+isin）
        ('neff', np.float64),
        ('Cplus', np.complex128), ('amp', np.float64), ('phase', np.float64),
        ('eta', np.float64)
    ])
    per_pair = np.array(pair_rows, dtype=per_pair_dtype)

    return per_idx, per_pair

# ----- Propagation -------
def build_E_bank_prop_from_per_idx(per_idx, E_bank, k0, z, use_amp_phase=True, alpha=None):
    """
    返回: E_bank_prop 形状 (n_all, G, G)，每一层是该模式在距离 z 处的复场。
    系数来自 per_idx 的 amp/phase（或直接用 C），不做积分求和。
    alpha: 可选损耗(1/m)，标量或按 idx 的数组。
    """
    idxs   = per_idx['idx'].astype(int)
    neff   = per_idx['neff'].astype(float)

    if use_amp_phase:
        C = per_idx['amp'] * np.exp(1j * per_idx['phase'])    # 用 amp/phase
    else:
        C = per_idx['C'].astype(np.complex128)                # 或直接用 C

    phase_z = np.exp(1j * k0 * neff * z)
    if alpha is None:
        att = 1.0
    else:
        att = np.exp(- (alpha if np.isscalar(alpha) else np.asarray(alpha)[idxs]) * z)

    factors = (C * phase_z * att).astype(np.complex128)       # (n_all,)

    # 广播：每张实场乘一个复系数 → 逐模传播场库
    E_bank_prop = factors[:, None, None] * E_bank.astype(np.complex128)
    return E_bank_prop


# -------生成特定复数场 -------

def gaussian_field(xs, ys, w0=8e-6, x0=0.0, y0=0.0, kx=0.0, ky=0.0, global_phase=0.0):
    X, Y = np.meshgrid(xs, ys, indexing='xy')
    amp = np.exp(-((X-x0)**2 + (Y-y0)**2) / (w0**2))
    phase = np.exp(1j*(kx*X + ky*Y + global_phase))
    return amp * phase

def vortex_gaussian_field(xs, ys, w0, x0=0.0, y0=0.0, q=1, global_phase=0.0):
    """
    高斯幅度 × 涡旋相位 e^{i q θ} 的复场
    xs, ys: 网格轴 (um)
    w0:     高斯腰斑 (um)
    x0,y0:  光斑中心 (um)
    q:      拓扑电荷（整数，可正负）
    """
    X, Y = np.meshgrid(xs, ys, indexing='xy')
    Xc, Yc = X - x0, Y - y0
    r2 = Xc**2 + Yc**2
    theta = np.arctan2(Yc, Xc)
    amp = np.exp(-r2 / (w0**2))
    phase = np.exp(1j * (q * theta + global_phase))
    return amp * phase  # 复场

def angular_spectrum_propagate(E0, xs, ys, wavelength, z, n=1.0):
    """
    角谱法自由空间传播，返回与 E0 同尺寸的复场 Ez(z)。
    xs, ys: 坐标轴（um），等间距采样
    wavelength: 波长（um）
    z: 传播距离（um）
    n: 介质折射率（默认 1.0）
    """
    k0 = 2*np.pi / wavelength
    k = n * k0

    Ny, Nx = E0.shape
    dx = xs[1] - xs[0]
    dy = ys[1] - ys[0]

    # 频域坐标
    fx = np.fft.fftfreq(Nx, d=dx)   # cycles/um
    fy = np.fft.fftfreq(Ny, d=dy)
    FX, FY = np.meshgrid(fx, fy, indexing='xy')
    kx = 2*np.pi*FX
    ky = 2*np.pi*FY
    kxy2 = kx**2 + ky**2

    # 传递函数 H = exp(i z * kz)，kz = sqrt(k^2 - kx^2 - ky^2)
    # 处理倏逝波：当 kx^2+ky^2>k^2 时，kz 取复数（自然出现衰减）
    kz = np.sqrt(np.maximum(0.0, k**2 - kxy2)) + 1j*np.sqrt(np.maximum(0.0, kxy2 - k**2))
    H = np.exp(1j * z * kz)

    # 角谱传播
    E0_spec = np.fft.fft2(E0)
    Ez_spec = E0_spec * H
    Ez = np.fft.ifft2(Ez_spec)
    return Ez