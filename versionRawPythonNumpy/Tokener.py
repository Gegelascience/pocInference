import json
import re

EOS_CANDIDATES = (
    "<|eot_id|>",
    "<|end_of_text|>",
    "<end_of_turn>",
    "<eos>",
    "</s>",
)
class Gemma3Tokenizer:
  """Tokenizer BPE pur Python lisant directement le fichier tokenizer.json de Gemma 3."""

  def __init__(self, tokenizer_json_path:str):
    with open(tokenizer_json_path, "r", encoding="utf-8") as f:
      data = json.load(f)

    # 1. Vocabulaire : texte -> ID et ID -> texte
    self.vocab: dict[str,int] = data["model"]["vocab"]
    self.id_to_token = {idx: tok for tok, idx in self.vocab.items()}

    # 2. Ajout des tokens spéciaux (added_tokens)
    self.special_tokens:dict[str,int] = {}
    for item in data.get("added_tokens", []):
      content:str = item["content"]
      idx:int = item["id"]
      self.vocab[content] = idx
      self.id_to_token[idx] = content
      self.special_tokens[content] = idx

    # Expression régulière pour isoler les tokens spéciaux (triés du plus long au plus court)
    sorted_specials = sorted(self.special_tokens.keys(), key=len, reverse=True)
    self.special_pattern = re.compile(
        "(" + "|".join(re.escape(s) for s in sorted_specials) + ")"
    )

    # 3. Règles de fusion BPE : (token_a, token_b) -> rang de priorité
    self.bpe_ranks:dict[tuple[str, ...], int] = {}
    for rank, merge in enumerate(data["model"]["merges"]):
      # Selon la version de tokenizers, merge est soit une chaîne "a b", soit une liste ["a", "b"]
      pair = tuple(merge.split(" ")) if isinstance(merge, str) else tuple(merge)
      self.bpe_ranks[pair] = rank

    self.cache:dict[str,list[str]] = {}  # Cache pour accélérer l'encodage des mots déjà vus
    self.eos_token_id = self.vocab.get("<eos>", 1)

  def _bpe(self, word:str):
    """Applique l'algorithme Byte-Pair Encoding sur un morceau de texte."""
    if word in self.cache:
      return self.cache[word]

    symbols = list(word)
    while len(symbols) > 1:
      # Trouver la paire adjacente avec le plus petit rang dans self.bpe_ranks
      pairs = [(symbols[i], symbols[i + 1]) for i in range(len(symbols) - 1)]
      best_pair = min(
          pairs, key=lambda p: self.bpe_ranks.get(p, float("inf"))
      )

      if best_pair not in self.bpe_ranks:
        break  # Plus aucune fusion possible

      # Fusionner toutes les occurrences de best_pair
      first, second = best_pair
      new_symbols:list[str] = []
      i = 0
      while i < len(symbols):
        if (
            i < len(symbols) - 1
            and symbols[i] == first
            and symbols[i + 1] == second
        ):
          new_symbols.append(first + second)
          i += 2
        else:
          new_symbols.append(symbols[i])
          i += 1
      symbols = new_symbols

    self.cache[word] = symbols
    return symbols

  def encode(self, text:str, add_bos:bool=False):
    """Convertit une chaîne de caractères en liste d'IDs."""
    token_ids = [self.vocab["<bos>"]] if add_bos else []

    # Séparation entre tokens spéciaux et texte normal
    chunks = self.special_pattern.split(text)

    for chunk in chunks:
      if not chunk:
        continue
      if chunk in self.special_tokens:
        token_ids.append(self.special_tokens[chunk])
      else:
        # Gemma remplace les espaces par '▁' (U+2581)
        normalized = chunk.replace(" ", "▁")
        for sub_token in self._bpe(normalized):
          if sub_token in self.vocab:
            token_ids.append(self.vocab[sub_token])
          else:
            # Repli sur les octets bruts UTF-8 (<0xXX>) pour les caractères inconnus
            for byte in sub_token.encode("utf-8"):
              byte_tok = f"<0x{byte:02X}>"
              if byte_tok in self.vocab:
                token_ids.append(self.vocab[byte_tok])

    return token_ids

  def decode(self, token_ids:list[int]):
    """Reconstruit le texte à partir d'une liste d'IDs."""
    pieces:list[str] = []
    byte_buffer = bytearray()

    for idx in token_ids:
      tok = self.id_to_token.get(idx, "")
      # Ignorer les balises de contrôle à l'affichage
      if tok in ("<bos>", "<eos>", "<pad>", "<start_of_turn>", "<end_of_turn>"):
        continue

      # Gestion des tokens d'octets bruts (<0xXX>) pour reconstruire les accents/emojis
      if len(tok) == 6 and tok.startswith("<0x") and tok.endswith(">"):
        byte_buffer.append(int(tok[3:5], 16))
      else:
        if byte_buffer:
          pieces.append(byte_buffer.decode("utf-8", errors="replace"))
          byte_buffer.clear()
        pieces.append(tok)

    if byte_buffer:
      pieces.append(byte_buffer.decode("utf-8", errors="replace"))

    # Remplacement inverse de '▁' par un espace standard
    return "".join(pieces).replace("▁", " ")


def _build_bytes_to_unicode() -> dict[int, str]:
  bs = (
      list(range(ord("!"), ord("~") + 1))
      + list(range(ord("¡"), ord("¬") + 1))
      + list(range(ord("®"), ord("ÿ") + 1))
  )
  cs = bs[:]
  n = 0
  for b in range(256):
    if b not in bs:
      bs.append(b)
      cs.append(256 + n)
      n += 1
  return {b:chr(c) for b, c in zip(bs, cs)}


# Regex officielle de pré-tokenisation Llama 3 / 3.1
# (utilise \p{L} / \p{N} si le module `regex` est installé, sinon repli ASCII/Latin)
LLAMA3_PAT_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|"
    r"[^\r\n\p{L}\p{N}]?\p{L}+|"
    r"\p{N}{1,3}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|"
    r"\s*[\r\n]+|"
    r"\s+(?!\S)|"
    r"\s+"
)
LLAMA3_PAT_FALLBACK = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|"
    r"[^\r\n\w]?(?:[^\W\d_])+|"
    r"\d{1,3}|"
    r" ?[^\s\w]+[\r\n]*|"
    r"\s*[\r\n]+|"
    r"\s+(?!\S)|"
    r"\s+"
)

try:
  import regex as _re_engine

  _LLAMA3_SPLIT_RE = _re_engine.compile(LLAMA3_PAT_REGEX)
except ImportError:
  _re_engine = re
  _LLAMA3_SPLIT_RE = re.compile(LLAMA3_PAT_FALLBACK)




class UnifiedTokenizer:

  def __init__(self, tokenizer_json_path: str):
    with open(tokenizer_json_path, "r", encoding="utf-8") as f:
      data = json.load(f)

    # 1. Vocabulaire
    vocab: dict[str, int] = data["model"]["vocab"]
    self.id_to_token: dict[int, str] = {idx: tok for tok, idx in vocab.items()}
    self.token_to_id: dict[str, int] = dict(vocab)

    # 2. Tokens spéciaux & added_tokens
    self.special_ids: set[int] = set()
    self.special_tokens: dict[str, int] = {}
    for item in data.get("added_tokens", []):
      tid = int(item["id"])
      content = item["content"]
      self.id_to_token[tid] = content
      self.token_to_id[content] = tid
      self.special_tokens[content] = tid
      if item.get("special", False):
        self.special_ids.add(tid)

    self.eos_token_ids: set[int] = self._find_eos_ids()
    self.eos_token_id: int | None = next(iter(self.eos_token_ids), None)

    # Regex pour isoler les added_tokens avant le découpage BPE (plus longs d'abord)
    if self.special_tokens:
      escaped = sorted(
          (re.escape(t) for t in self.special_tokens), key=len, reverse=True
      )
      self._special_split_re = re.compile("(" + "|".join(escaped) + ")")
    else:
      self._special_split_re = None

    # 3. Table des merges BPE : (tok_a, tok_b) -> rang
    self.bpe_ranks: dict[tuple[str, str], int] = {}
    for rank, merge in enumerate(data["model"].get("merges", [])):
      if isinstance(merge, str):
        parts = tuple(merge.split(" ", 1))
      else:
        parts = (merge[0], merge[1])
      if len(parts) == 2:
        self.bpe_ranks[parts] = rank

    self._bpe_cache: dict[str, list[str]] = {}

    # 4. Détection Llama 3 (ByteLevel) vs Gemma (SentencePiece)
    full_cfg = json.dumps(data)
    self.is_byte_level = '"ByteLevel"' in json.dumps(data.get("decoder", {}))
    self._bytes_to_unicode = (
        _build_bytes_to_unicode() if self.is_byte_level else {}
    )
    self._unicode_to_bytes = {
        v: k for k, v in self._bytes_to_unicode.items()
    }
    self._byte_fallback_re = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")

    # Config BOS / préfixe espace
    self.bos_token_id = self._find_bos_id(data)
    self.add_bos = self._detect_add_bos(full_cfg)
    self.add_prefix_space = '"prepend": "▁"' in full_cfg or '"add_prefix_space": true' in full_cfg

  def _find_bos_id(self, data: dict) -> int | None:
    for candidate in ("<|begin_of_text|>", "<bos>", "<s>"):
      if candidate in self.special_tokens:
        return self.special_tokens[candidate]
    return None

  def _find_eos_ids(self) -> set[int]:
    """Retourne l'ensemble des IDs de fin de séquence / tour connus."""
    found: set[int] = set()
    for candidate in EOS_CANDIDATES:
      if candidate in self.special_tokens:
        found.add(self.special_tokens[candidate])
    return found

  def _detect_add_bos(self, full_cfg: str) -> bool:
    # Gemma et Llama 3 ajoutent généralement BOS automatiquement en début de séquence
    return (
        "<|begin_of_text|>" in full_cfg
        or "<bos>" in full_cfg
        or '"add_bos_token": true' in full_cfg
    )

  def _bpe(self, token: str) -> list[str]:
    """Applique les fusions BPE sur un mot/fragment pré-tokenisé."""
    if token in self._bpe_cache:
      return self._bpe_cache[token]

    word = list(token)
    if len(word) <= 1:
      self._bpe_cache[token] = word
      return word

    while len(word) > 1:
      best_pair = None
      best_rank = float("inf")
      for i in range(len(word) - 1):
        pair = (word[i], word[i + 1])
        rank = self.bpe_ranks.get(pair)
        if rank is not None and rank < best_rank:
          best_rank = rank
          best_pair = pair

      if best_pair is None:
        break

      first, second = best_pair
      new_word: list[str] = []
      i = 0
      while i < len(word):
        if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
          new_word.append(first + second)
          i += 2
        else:
          new_word.append(word[i])
          i += 1
      word = new_word

    self._bpe_cache[token] = word
    return word

  def _encode_plain_text(self, text: str) -> list[int]:
    if not text:
      return []

    ids: list[int] = []
    if self.is_byte_level:
      # --- Mode Llama 3.1 (Regex + ByteLevel BPE) ---
      for chunk in _LLAMA3_SPLIT_RE.findall(text):
        encoded_chunk = "".join(
            self._bytes_to_unicode[b] for b in chunk.encode("utf-8")
        )
        for bpe_tok in self._bpe(encoded_chunk):
          tid = self.token_to_id.get(bpe_tok)
          if tid is not None:
            ids.append(tid)
          else:
            # Repli octet par octet si un symbole est absent
            for ch in bpe_tok:
              ids.append(self.token_to_id[ch])
    else:
      # --- Mode Gemma 3 (SentencePiece BPE + ByteFallback <0xXX>) ---
      normalized = text.replace(" ", "▁")
      if self.add_prefix_space and not normalized.startswith("▁"):
        normalized = "▁" + normalized

      # Remplacer les caractères hors vocabulaire par leurs tokens <0xXX>
      symbols: list[str] = []
      for ch in normalized:
        if ch in self.token_to_id:
          symbols.append(ch)
        else:
          for b in ch.encode("utf-8"):
            symbols.append(f"<0x{b:02X}>")

      # BPE sur la séquence de symboles initiaux
      word = symbols
      while len(word) > 1:
        best_pair = None
        best_rank = float("inf")
        for i in range(len(word) - 1):
          pair = (word[i], word[i + 1])
          rank = self.bpe_ranks.get(pair)
          if rank is not None and rank < best_rank:
            best_rank = rank
            best_pair = pair
        if best_pair is None:
          break
        first, second = best_pair
        new_word = []
        i = 0
        while i < len(word):
          if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
            new_word.append(first + second)
            i += 2
          else:
            new_word.append(word[i])
            i += 1
        word = new_word

      for tok in word:
        ids.append(self.token_to_id[tok])

    return ids

  def token_to_bytes(
      self, token_id: int, skip_special_tokens: bool = True
  ) -> bytes:
    """Convertit un token_id unique en octets UTF-8 bruts."""
    if skip_special_tokens and token_id in self.special_ids:
      return b""

    tok = self.id_to_token.get(token_id, "")
    if not tok:
      return b""

    if self.is_byte_level:
      # Mode Llama 3 / Byte-Level BPE
      out = bytearray()
      for ch in tok:
        if ch in self._unicode_to_bytes:
          out.append(self._unicode_to_bytes[ch])
        else:
          out.extend(ch.encode("utf-8"))
      return bytes(out)

    # Mode Gemma (SentencePiece + ByteFallback <0xXX>)
    m = self._byte_fallback_re.match(tok)
    if m:
      return bytes([int(m.group(1), 16)])
    return tok.replace("▁", " ").encode("utf-8")

  def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
    """Décode une liste complète d'IDs en chaîne UTF-8."""
    raw = b"".join(
        self.token_to_bytes(tid, skip_special_tokens=skip_special_tokens)
        for tid in token_ids
    )
    return raw.decode("utf-8", errors="replace")

  def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
    """Encode une chaîne en liste d'IDs (compatible Llama 3.1 et Gemma 3)."""
    ids: list[int] = []
    if add_special_tokens and self.add_bos and self.bos_token_id is not None:
      # Éviter de dupliquer BOS si le texte commence déjà par le token BOS
      bos_str = self.id_to_token.get(self.bos_token_id, "")
      if not bos_str or not text.startswith(bos_str):
        ids.append(self.bos_token_id)

    if self._special_split_re is None:
      ids.extend(self._encode_plain_text(text))
      return ids

    for segment in self._special_split_re.split(text):
      if not segment:
        continue
      if segment in self.special_tokens:
        ids.append(self.special_tokens[segment])
      else:
        ids.extend(self._encode_plain_text(segment))

    return ids