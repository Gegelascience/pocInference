import numpy as np
import numpy.typing as npt
from CacheKV import KVCache
from utils import StreamDecoder, load_safetensors_bf16_to_fp32, sample_token, ModelConfig
from GemmaTokener import Gemma3Tokenizer


class Llama3Numpy:

  def __init__(self, model_dir: str):
    # Charger config.json, tokenizer, weights (et pré-transposer comme dans GemmaFast_2)
    self.modelConfig =ModelConfig(f"{model_dir}/config.json")
    
    self.tokenizer = Gemma3Tokenizer(f"{model_dir}/tokenizer.json")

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