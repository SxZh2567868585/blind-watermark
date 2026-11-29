"""算法与应用的集中配置项。

所有影响水印强度 / 容量 / 鲁棒性的参数都放在这里，便于后续调参。
修改本文件时请保持下列恒等式成立：

    SLOT_PERIOD == TILE_MX * TILE_MY * PAIRS_PER_BLOCK
    TOTAL_BITS  == SYNC_BITS + RS_N * 8
    RS_K        == RS_N - RS_PARITY
    RS_K        == MAGIC_SIZE + NONCE_SIZE + MAX_CIPHER_BYTES
"""

from __future__ import annotations

from dataclasses import dataclass

# ---------------------------------------------------------------------------
# 槽位几何（嵌入网格）
# ---------------------------------------------------------------------------
# 图像按 8x8 分块（与 JPEG 网格一致）。每个块用 PAIRS_PER_BLOCK 组中频系数对，
# 每组承载 1 个比特槽。比特槽按「块坐标线性取模」映射：
#     slot = ((by * TILE_MX + bx) * PAIRS_PER_BLOCK + p) mod SLOT_PERIOD
# 线性取模使得图像任意平移（裁剪）等价于槽位的循环移位，提取端用相关搜索恢复。
TILE_MX = 32               # 平铺周期（横向，单位：8x8 块）
TILE_MY = 16               # 平铺周期（纵向，单位：8x8 块）
PAIRS_PER_BLOCK = 4        # 每个 8x8 块使用的中频系数对数量
SLOT_PERIOD = TILE_MX * TILE_MY * PAIRS_PER_BLOCK   # 2048

BLOCK_SIZE = 8             # 8x8 DCT（与 JPEG 网格一致）

# 8x8 DCT 中低频系数对：(u1, v1, u2, v2)，两组位置对称、JPEG 量化步长相近。
# 只用低频偏中的系数：视觉不敏感，又能在 JPEG 压缩中存活。
COEFF_PAIRS: tuple[tuple[int, int, int, int], ...] = (
    (0, 2, 2, 0),
    (1, 2, 2, 1),
    (1, 1, 2, 2),
    (0, 3, 3, 0),
)

# ---------------------------------------------------------------------------
# 比特流结构
# ---------------------------------------------------------------------------
#   [SYNC 96 bit 固定同步图样（不加密，用于定位循环移位）]
#   [RS(240,210) 码字 1920 bit：MAGIC+确定性nonce+ChaCha20(JSON) ]
SYNC_BITS = 96
RS_N = 240                 # 缩短 RS 码字长度（字节）
RS_PARITY = 30             # 校验字节：可纠 15 个未知位置字节错误，或 30 个擦除
RS_K = RS_N - RS_PARITY    # 210 字节信息
CODEWORD_BITS = RS_N * 8   # 1920
TOTAL_BITS = SYNC_BITS + CODEWORD_BITS     # 2016（占 SLOT_PERIOD 的 98.4%）
assert SLOT_PERIOD >= TOTAL_BITS

# ---------------------------------------------------------------------------
# 载荷容器
# ---------------------------------------------------------------------------
MAGIC = b"BLINDWM-TOOL-V1!"            # 16 字节魔数（RS 保护内，明文可读）
MAGIC_SIZE = len(MAGIC)
NONCE_SIZE = 8                          # 内容确定性 nonce（明文），派生方式见 encoder.encode_framed
MAX_CIPHER_BYTES = RS_K - MAGIC_SIZE - NONCE_SIZE   # 186 字节（zlib 压缩后）
TOOL_NAME = "盲水印工具"
TOOL_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# 感知掩蔽：按 8x8 块的局部标准差自适应调整强度
# alpha = clip(活跃度/图像参考值, MIN, MAX) × clip(活跃度/绝对参考值, FLAT_MIN, 1)
# 第二项抑制「整图平坦」场景的强度（人对平坦区的失真最敏感）
# ---------------------------------------------------------------------------
ACTIVITY_PERCENTILE = 70.0   # 图像内参考值取全图块活跃度的分位数（随题材自适应）
ACTIVITY_FLOOR = 1.5         # 参考值下限，避免纯色图强度被压到极低
ACTIVITY_MIN = 0.45          # 最小强度系数（第一项）
ACTIVITY_MAX = 1.70          # 最大强度系数（第一项）
ACTIVITY_FLAT_REF = 8.0      # 绝对平坦参考：局部标准差低于它的块按比例减弱
ACTIVITY_FLAT_MIN = 0.50     # 平坦区强度下限（第二项）

# 冗余度自适应：重复次数少的图（小图）适当加强，大图减弱
REP_REF = 14.0               # 参考每比特重复次数
SIZE_FACTOR_MIN = 0.80
SIZE_FACTOR_MAX = 1.10

# 提取端把系数差值归一化为软信息的参考幅度（与档位无关，只影响擦除排序）
T_REF = 10.0

# ---------------------------------------------------------------------------
# 强度档位（T：系数差值的目标幅度；margin：允许的最大改写幅度，单位 T）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StrengthProfile:
    key: str
    label: str
    T: float
    margin: float
    description: str


STRENGTH_PROFILES: dict[str, StrengthProfile] = {
    "balanced": StrengthProfile(
        key="balanced",
        label="平衡（推荐）",
        T=7.2,
        margin=3.0,
        description="画质与抗攻击能力兼顾：可抗 JPEG 压缩、50%–200% 缩放与轻度裁剪。",
    ),
    "invisible": StrengthProfile(
        key="invisible",
        label="高不可见性",
        T=5.8,
        margin=3.0,
        description="画质优先，PSNR/SSIM 更高；抗强压缩与小图场景能力弱于「平衡」。",
    ),
    "robust": StrengthProfile(
        key="robust",
        label="高鲁棒性",
        T=9.6,
        margin=3.4,
        description="抗压缩/缩放/裁剪最强，画质损失相对更大（仍远低于可见阈值）。",
    ),
}
DEFAULT_STRENGTH = "balanced"

# ---------------------------------------------------------------------------
# 提取阶段的搜索策略（由粗到细的多分辨率缩放扫描，不依赖图像内容）
# ---------------------------------------------------------------------------
# 缩放还原系数 u = 1/s（s 为接收图相对原网格的缩放）。
# 扫描在「整图降采样探针」上进行：保证每个比特有足够的重复次数，
# 让内容噪声在对消后不淹没水印信号；随后在全图上细化并解码。
SCALE_MIN = 0.48
SCALE_MAX = 2.02
SCALE_STEP1 = 0.003          # 第一轮粗扫描步长（按还原系数 u 均匀扫描；u 的量化误差
                             # 决定网格漂移 = 步长×探针边长，必须 ≤ ~2 像素）
PROBE_CROP_PASS1 = 700       # 第一轮探针：左上角原生分辨率裁剪边长（小窗口换速度）
PROBE_CROP = 1400            # 第二轮探针：更大的原生分辨率裁剪（更稳的评分）
REFINE_TOP = 6               # 进入第二轮细化的候选缩放数
REFINE_SPAN = 0.004          # 第二轮：±SPAN，步长 REFINE_STEP
REFINE_STEP = 0.001
REFINE2_TOP = 3              # 全图解码的候选数
REFINE2_SPAN = 0.0015
REFINE2_STEP = 0.0005
# 提取端单次全图重采样的像素上限：超过则跳过该缩放假设
RESAMPLE_PIXEL_CAP = 24_000_000

# 同步相关得分阈值（幅值无关的归一化互相关）：低于它认为「没有可识别的同步信号」。
# 96 位同步图样下，纯噪声图的最高得分经验上约 0.45~0.55，含水印图在正确对齐处约 0.9+，
# 阈值取两者之间的经验值；验收脚本会复核误报率。
SYNC_SCORE_MIN = 0.62
# 解码尝试：每个假设下按相关得分取前 N 个循环移位
SHIFT_CANDIDATES = 6
# 纠错擦除策略：按字节可靠度从低到高标记的擦除数量（≤ RS_PARITY）
ERASURE_SCHEDULE: tuple[int, ...] = (0, 15, RS_PARITY)

# ---------------------------------------------------------------------------
# 密钥派生
# ---------------------------------------------------------------------------
PBKDF2_ITERATIONS = 60_000
KEY_SALT = b"blind-watermark/v2/key-derivation"

# ---------------------------------------------------------------------------
# 输入图片约束
# ---------------------------------------------------------------------------
IMAGE_EXTS = (".png", ".bmp", ".jpg", ".jpeg", ".webp")
MIN_IMAGE_SIDE = 96         # 单边下限
MAX_PIXELS = 100_000_000    # 1 亿像素上限，防止异常大图拖垮内存
# 嵌入的最低冗余要求：每比特重复次数 = 块数×4 / TOTAL_BITS。
# 低于该值时纠错码无法保证可靠提取，直接拒绝嵌入（建议 ≥ 640×480，重复约 9.5 次）。
MIN_REPEATS = 4.0


def get_strength(key: str) -> StrengthProfile:
    return STRENGTH_PROFILES.get(key, STRENGTH_PROFILES[DEFAULT_STRENGTH])
