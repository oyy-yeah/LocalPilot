"""GGUF 文件解析：直接下载模型的用户没有 Ollama，也能做显存预算。

只读文件头元数据（架构、层数、KV 头数、上下文长度），
据此估算每 token 的 KV Cache 占用，给出上下文推荐。
GGUF 格式：magic 'GGUF' + version u32 + tensor_count u64 + metadata_kv_count u64，
随后是键值对：key 为 u64 长度前缀字符串，value 带 u32 类型标记。
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

# GGUF 元数据类型
_T = {0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2), 4: ("<I", 4),
      5: ("<i", 4), 6: ("<f", 4), 7: ("<B", 1), 10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8)}


class GGUFError(RuntimeError):
    pass


@dataclass
class GGUFInfo:
    path: str
    file_size_bytes: int
    architecture: str | None
    name: str | None
    block_count: int | None
    head_count: int | None
    head_count_kv: int | None
    embedding_length: int | None
    context_length: int | None
    quantization: str | None

    @property
    def head_dim(self) -> int | None:
        if self.embedding_length and self.head_count:
            return self.embedding_length // self.head_count
        return None

    @property
    def kv_bytes_per_token(self) -> int | None:
        """FP16 KV Cache 每 token 字节数：2(K+V) × 层数 × KV头数 × head_dim × 2字节。"""
        if self.block_count and self.head_count_kv and self.head_dim:
            return 2 * self.block_count * self.head_count_kv * self.head_dim * 2
        return None

    def recommend_ctx(self, vram_total_mib: int, vram_used_by_others_mib: int = 0) -> int | None:
        """按显存预算推荐上下文：总量 − 其他程序 − 权重 − 256MiB 安全余量。"""
        per_token = self.kv_bytes_per_token
        if not per_token:
            return None
        budget = (vram_total_mib - vram_used_by_others_mib - 256) * 1024**2 - self.file_size_bytes
        if budget <= 0:
            return 2048
        max_ctx = budget // per_token
        for ctx in (131072, 65536, 40960, 32768, 16384, 8192, 4096, 2048):
            if ctx <= max_ctx:
                return ctx
        return 2048

    def to_dict(self) -> dict:
        return {
            "path": self.path, "file_size_bytes": self.file_size_bytes,
            "architecture": self.architecture, "name": self.name,
            "block_count": self.block_count, "head_count": self.head_count,
            "head_count_kv": self.head_count_kv,
            "embedding_length": self.embedding_length,
            "context_length": self.context_length,
            "quantization": self.quantization,
            "kv_kib_per_token": (self.kv_bytes_per_token / 1024) if self.kv_bytes_per_token else None,
        }


def _read_str(f) -> str:
    raw = f.read(8)
    if len(raw) < 8:
        raise GGUFError("GGUF 文件不完整")
    (length,) = struct.unpack("<Q", raw)
    return f.read(length).decode("utf-8", errors="replace")


def _read_value(f, vtype: int):
    if vtype == 8:  # string
        return _read_str(f)
    if vtype == 9:  # array
        raw = f.read(4)
        (elem_type,) = struct.unpack("<I", raw)
        (count,) = struct.unpack("<Q", f.read(8))
        return [_read_value(f, elem_type) for _ in range(count)]
    fmt = _T.get(vtype)
    if not fmt:
        raise GGUFError(f"未知 GGUF 元数据类型 {vtype}")
    return struct.unpack(fmt[0], f.read(fmt[1]))[0]


def parse_gguf(path: str | Path) -> GGUFInfo:
    p = Path(path)
    if not p.exists():
        raise GGUFError(f"文件不存在：{p}")
    with p.open("rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise GGUFError(f"不是 GGUF 文件：{p}")
        version, _tensors, kv_count = struct.unpack("<IQQ", f.read(20))
        if version not in (2, 3):
            raise GGUFError(f"不支持的 GGUF 版本 {version}")
        meta: dict = {}
        for _ in range(kv_count):
            key = _read_str(f)
            (vtype,) = struct.unpack("<I", f.read(4))
            value = _read_value(f, vtype)
            if not isinstance(value, list):  # 跳过词表等大数组
                meta[key] = value
    arch = meta.get("general.architecture")
    prefix = f"{arch}." if arch else ""
    file_type = meta.get("general.file_type")
    quant_map = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 15: "Q4_K_M", 16: "Q5_K_M", 17: "Q6_K"}
    return GGUFInfo(
        path=str(p), file_size_bytes=p.stat().st_size,
        architecture=arch, name=meta.get("general.name"),
        block_count=meta.get(prefix + "block_count"),
        head_count=meta.get(prefix + "attention.head_count"),
        head_count_kv=meta.get(prefix + "attention.head_count_kv") or meta.get(prefix + "attention.head_count"),
        embedding_length=meta.get(prefix + "embedding_length"),
        context_length=meta.get(prefix + "context_length"),
        quantization=quant_map.get(file_type) if isinstance(file_type, int) else None,
    )
