import numpy as np
import numpy.typing as npt
from CacheKV import KVCache
from utils import StreamDecoder, load_safetensors_bf16_to_fp32, sample_token, ModelConfig
from versionRawPythonNumpy.Tokener import UnifiedTokenizer


class Llama3Numpy:

  def __init__(self, model_dir: str):
    # Charger config.json, tokenizer, weights (et pré-transposer comme dans GemmaFast_2)
    self.modelConfig =ModelConfig(f"{model_dir}/config.json")
    
    self.tokenizer = UnifiedTokenizer(f"{model_dir}/tokenizer.json")

    print("Chargement des poids...")
    self.weights = load_safetensors_bf16_to_fp32(
        f"{model_dir}/model.safetensors"
    )

    print("precalcul des transposées...")

    proj_suffixes = (
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
        "self_attn.o_proj.weight",
        "mlp.gate_proj.weight",
        "mlp.up_proj.weight",
        "mlp.down_proj.weight",
    )
    for key in list(self.weights.keys()):
        if key.endswith(proj_suffixes):
            self.weights[key + "_T"] = np.ascontiguousarray(self.weights[key].T)

    self.weights["model.embed_tokens.weight_T"] = np.ascontiguousarray(self.weights["model.embed_tokens.weight"].T)
    
    self.rope_theta = float(self.modelConfig.cfg.get("rope_theta", 500000.0))
    self.head_dim = int(self.modelConfig.cfg.get("head_dim", self.modelConfig.dim // self.modelConfig.n_heads))
    self.scale = 1.0 / np.sqrt(self.head_dim)

  def rms_norm(
      self, x: npt.NDArray[np.floating], weight: npt.NDArray[np.float32]
  ):
    x_f32 = x.astype(np.float32, copy=False)
    norm = np.sqrt(np.mean(x_f32 * x_f32, axis=-1, keepdims=True) + self.modelConfig.eps)
    return ((x_f32 / norm) * weight).astype(x.dtype, copy=False)

  def silu(self, x: npt.NDArray[np.floating]):
    return x / (np.float32(1.0) + np.exp(-x))

  def forward(self, token_ids: list[int], cache: KVCache):
    seq_len = len(token_ids)
    start_pos = cache.seq_len

    # 1. Embeddings directs (sans * sqrt(dim))
    h = self.weights["model.embed_tokens.weight"][token_ids]

    mask = None
    if seq_len > 1:
      past_mask = np.zeros((seq_len, start_pos), dtype=np.float32)
      curr_mask = np.triu(
          np.full((seq_len, seq_len), -1e9, dtype=np.float32), k=1
      )
      mask = np.concatenate([past_mask, curr_mask], axis=1)

    for i in range(self.modelConfig.n_layers):
      prefix = f"model.layers.{i}"

      # 2. Attention + RoPE + GQA
      h_norm = self.rms_norm(h, self.weights[f"{prefix}.input_layernorm.weight"])
      q = (
          h_norm @ self.weights[f"{prefix}.self_attn.q_proj.weight_T"]
      ).reshape(seq_len, self.modelConfig.n_heads, self.head_dim)
      k = (
          h_norm @ self.weights[f"{prefix}.self_attn.k_proj.weight_T"]
      ).reshape(seq_len, self.modelConfig.n_kv_heads, self.head_dim)
      v = (
          h_norm @ self.weights[f"{prefix}.self_attn.v_proj.weight_T"]
      ).reshape(seq_len, self.modelConfig.n_kv_heads, self.head_dim)

      q = self.apply_rope(q, start_pos, self.rope_theta)
      k = self.apply_rope(k, start_pos, self.rope_theta)

      k, v = cache.update(i, k, v)

      n_rep = self.modelConfig.n_heads // self.modelConfig.n_kv_heads
      k_rep = np.repeat(k, n_rep, axis=1)
      v_rep = np.repeat(v, n_rep, axis=1)

      scores = (q.transpose(1, 0, 2) @ k_rep.transpose(1, 2, 0)) * self.scale
      if mask is not None:
        scores += mask[None, :, :]

      attn_out = (
          (self.softmax(scores) @ v_rep.transpose(1, 0, 2))
          .transpose(1, 0, 2)
          .reshape(seq_len, -1)
      )
      attn_proj = attn_out @ self.weights[f"{prefix}.self_attn.o_proj.weight_T"]
      h = h + attn_proj

      # 3. MLP SwiGLU (SiLU)
      mlp_in = self.rms_norm(
          h, self.weights[f"{prefix}.post_attention_layernorm.weight"]
      )
      gate = self.silu(mlp_in @ self.weights[f"{prefix}.mlp.gate_proj.weight_T"])
      up = mlp_in @ self.weights[f"{prefix}.mlp.up_proj.weight_T"]
      mlp_out = (gate * up) @ self.weights[f"{prefix}.mlp.down_proj.weight_T"]
      h = h + mlp_out

    cache.advance(seq_len)

    # Normalisation finale sur le dernier token uniquement
    h_last = self.rms_norm(h[-1:], self.weights["model.norm.weight"])[0]
    return h_last @ self.weights["model.embed_tokens.weight_T"]

  def apply_rope(
    self,
    x: npt.NDArray[np.float32] | npt.NDArray[np.float64],
    start_pos: int,
    theta_base: float = 500_000.0,
    factor: float = 8.0,
    low_freq_factor: float = 1.0,
    high_freq_factor: float = 4.0,
    original_max_pos: int = 8192,
) -> npt.NDArray[np.float32] | npt.NDArray[np.float64]:
    # x attendu de forme (seq_len, n_heads, head_dim)
    seq_len = x.shape[0]
    half_dim = self.modelConfig.head_dim // 2

    inv_freq = 1.0 / (
        theta_base ** (np.arange(0, half_dim, dtype=np.float64) / half_dim)
    )

    low_freq_wavelen = original_max_pos / low_freq_factor
    high_freq_wavelen = original_max_pos / high_freq_factor
    wavelens = (2.0 * np.pi) / inv_freq

    scaled_freq = np.where(wavelens > low_freq_wavelen, inv_freq / factor, inv_freq)
    smooth_mask = (wavelens >= high_freq_wavelen) & (wavelens <= low_freq_wavelen)
    smooth = (original_max_pos / wavelens - low_freq_factor) / (
        high_freq_factor - low_freq_factor
    )
    smoothed_freq = (1.0 - smooth) * (inv_freq / factor) + smooth * inv_freq
    freqs = np.where(smooth_mask, smoothed_freq, scaled_freq)

    pos = np.arange(start_pos, start_pos + seq_len, dtype=np.float64)[:, None]
    angles = pos * freqs[None, :]

    cos = np.cos(angles)[:, None, :].astype(x.dtype)
    sin = np.sin(angles)[:, None, :].astype(x.dtype)

    x1, x2 = x[..., :half_dim], x[..., half_dim:]
    return np.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)

  def softmax(self, x: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
    x_f32 = x.astype(np.float32, copy=False)
    shifted = x_f32 - np.max(x_f32, axis=-1, keepdims=True)
    exp_x = np.exp(shifted)
    return (exp_x / np.sum(exp_x, axis=-1, keepdims=True)).astype(x.dtype, copy=False)

  def generate(
    self,
    prompt: str,
    max_new_tokens: int = 256,
    stop_token_ids: set[int] | None = None,):
    
    prompt_ids: list[int] = self.tokenizer.encode(prompt)
    max_ctx = int(self.modelConfig.cfg.get("max_position_embeddings", 131072))
    cache_len = min(len(prompt_ids) + max_new_tokens, max_ctx)
    cache = KVCache(self.modelConfig.n_layers, cache_len, self.modelConfig.n_kv_heads, self.modelConfig.head_dim)  # à adapter selon la signature de votre KVCache
    decoder = StreamDecoder(self.tokenizer)
    stop_ids = stop_token_ids or set()

    # 2. Prefill
    logits = self.forward(prompt_ids, cache)
    next_token = int(sample_token(logits))
    generated_ids: list[int] = []

    if next_token not in stop_ids:
      generated_ids.append(next_token)
      decoder.push(next_token)

      print(max_new_tokens - 1)
      # 3. Décodage auto-régressif
      for _ in range(max_new_tokens - 1):
        logits = self.forward([next_token], cache)
        next_token = int(sample_token(logits))
        if next_token in stop_ids:
          break
        generated_ids.append(next_token)
        decoder.push(next_token)

    # 4. Décodage final en texte (en plus du streaming éventuel)
    text = self.tokenizer.decode(generated_ids)
    return text, generated_ids
