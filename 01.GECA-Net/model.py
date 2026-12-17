"""GECA-Net: a residual genotype encoder, a weather Transformer and bidirectional cross-attention."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvResBlock1D(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, kernel_size=7, dropout=0.1):
        super().__init__()
        assert kernel_size % 2 == 1
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, stride, kernel_size // 2, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.dropout = nn.Dropout(dropout)
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, 1, stride, bias=False),
                nn.BatchNorm1d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        identity = self.shortcut(x)
        out = self.dropout(F.gelu(self.bn1(self.conv1(x))))
        out = self.bn2(self.conv2(out))
        return F.gelu(out + identity)


class GenotypeEncoder(nn.Module):
    def __init__(
        self,
        out_dim=128,
        hidden_channels=(32, 64, 128, 128),
        strides=(2, 2, 2, 2),
        kernel_size=7,
        dropout=0.1,
        input_pool_kernel=8,
        use_maxpool=True,
    ):
        super().__init__()
        assert len(hidden_channels) == len(strides)

        self.input_pool = nn.AvgPool1d(input_pool_kernel, input_pool_kernel, ceil_mode=True)

        blocks = []
        in_ch = 1
        for out_ch, stride in zip(hidden_channels, strides):
            blocks.append(ConvResBlock1D(in_ch, out_ch, stride, kernel_size, dropout))
            in_ch = out_ch
        self.blocks = nn.Sequential(*blocks)

        self.out_channels = in_ch  # Channel count for the sequence projection.

        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.use_maxpool = use_maxpool
        if use_maxpool:
            self.max_pool = nn.AdaptiveMaxPool1d(1)
            proj_in_dim = in_ch * 2
        else:
            proj_in_dim = in_ch
        self.proj = nn.Linear(proj_in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)

    def _backbone(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        x = self.input_pool(x)
        x = self.blocks(x)  # [B, C, L']
        return x

    def forward_seq(self, x):
        """Return genotype tokens [batch, positions, channels] for cross-attention."""
        x = self._backbone(x)
        return x.transpose(1, 2).contiguous()

    def forward(self, x):
        """Return a pooled embedding [batch, out_dim]."""
        x = self._backbone(x)
        avg_feat = self.avg_pool(x).squeeze(-1)
        if self.use_maxpool:
            max_feat = self.max_pool(x).squeeze(-1)
            feat = torch.cat([avg_feat, max_feat], dim=-1)
        else:
            feat = avg_feat
        return self.norm(self.proj(feat))


class LearnablePositionalEncoding(nn.Module):
    def __init__(self, max_len, d_model):
        super().__init__()
        self.pos_embed = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x):
        T = x.size(1)
        if T > self.pos_embed.size(1):
            raise ValueError(f"Sequence length {T} exceeds max_len {self.pos_embed.size(1)}")
        return x + self.pos_embed[:, :T, :]


def masked_mean_max_pooling(x, mask, eps=1e-8):
    m = mask.unsqueeze(-1).float()
    x_masked = x * m
    mean = x_masked.sum(dim=1) / m.sum(dim=1).clamp_min(eps)
    x_for_max = x.masked_fill(m == 0, float("-inf"))
    maxv = x_for_max.max(dim=1).values
    maxv = torch.where(maxv == float("-inf"), torch.zeros_like(maxv), maxv)
    return torch.cat([mean, maxv], dim=-1)


class WeatherEncoder(nn.Module):
    def __init__(
        self,
        in_dim,
        d_model=128,
        nhead=4,
        num_layers=3,
        dim_feedforward=256,
        dropout=0.1,
        max_len=365,
        out_dim=128,
        use_input_norm=True,
    ):
        super().__init__()
        self.d_model = d_model

        if use_input_norm:
            self.input_proj = nn.Sequential(
                nn.Linear(in_dim, d_model), nn.GELU(), nn.LayerNorm(d_model),
            )
        else:
            self.input_proj = nn.Linear(in_dim, d_model)

        self.pos_encoding = LearnablePositionalEncoding(max_len, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.proj = nn.Linear(d_model * 2, out_dim)
        self.norm = nn.LayerNorm(out_dim)

    def forward_seq(self, weather, weather_mask):
        """Return daily tokens [batch, days, d_model] and the valid-day mask."""
        x = self.input_proj(weather)
        x = self.pos_encoding(x)
        key_padding_mask = (weather_mask == 0)
        all_masked = key_padding_mask.all(dim=1, keepdim=True)
        key_padding_mask = key_padding_mask & ~all_masked
        x = self.transformer(x, src_key_padding_mask=key_padding_mask)
        return x, weather_mask

    def forward(self, weather, weather_mask):
        """Return a pooled embedding [batch, out_dim]."""
        x, mask = self.forward_seq(weather, weather_mask)
        pooled = masked_mean_max_pooling(x, mask)
        return self.norm(self.proj(pooled))


class GenoWeatherModel(nn.Module):
    def __init__(
        self,
        weather_in_dim=None,
        mode="weather",
        num_envs=None,
        env_emb_dim=32,
        geno_emb_dim=128,
        weather_emb_dim=128,
        hidden_dim=128,
        out_dim=1,
        geno_hidden_channels=(32, 64, 128, 128),
        geno_strides=(2, 2, 2, 2),
        geno_kernel_size=7,
        geno_dropout=0.1,
        input_pool_kernel=8,
        use_maxpool=True,
        weather_d_model=128,
        weather_nhead=4,
        weather_num_layers=3,
        weather_dim_feedforward=256,
        weather_dropout=0.1,
        max_days=365,
        weather_use_input_norm=True,
        predictor_dropout=0.1,
        cross_attn_heads=4,
    ):
        super().__init__()
        if mode not in ["weather", "env_embedding"]:
            raise ValueError(f"mode must be 'weather' or 'env_embedding', got {mode}")
        self.mode = mode
        self.hidden_dim = hidden_dim

        # ---------- Genotype Encoder ----------
        self.geno_encoder = GenotypeEncoder(
            out_dim=geno_emb_dim,
            hidden_channels=geno_hidden_channels,
            strides=geno_strides,
            kernel_size=geno_kernel_size,
            dropout=geno_dropout,
            input_pool_kernel=input_pool_kernel,
            use_maxpool=use_maxpool,
        )

        # ---------- Weather / Env Encoder ----------
        if self.mode == "weather":
            if weather_in_dim is None:
                raise ValueError("weather_in_dim must be provided when mode='weather'.")
            self.env_embedding = None
            self.weather_encoder = WeatherEncoder(
                in_dim=weather_in_dim,
                d_model=weather_d_model,
                nhead=weather_nhead,
                num_layers=weather_num_layers,
                dim_feedforward=weather_dim_feedforward,
                dropout=weather_dropout,
                max_len=max_days,
                out_dim=weather_emb_dim,
                use_input_norm=weather_use_input_norm,
            )
            self.weather_seq_dim = weather_d_model
        else:
            if num_envs is None:
                raise ValueError("num_envs must be provided when mode='env_embedding'.")
            self.env_embedding = nn.Embedding(num_envs, env_emb_dim)
            nn.init.normal_(self.env_embedding.weight, mean=0.0, std=0.02)
            # For the optional identifier baseline, each environment has one token.
            self.env_mlp = nn.Sequential(
                nn.Linear(env_emb_dim, weather_d_model),
                nn.GELU(),
                nn.LayerNorm(weather_d_model),
            )
            # Match the auxiliary output dimension of the weather encoder.
            self.env_pooled_proj = nn.Sequential(
                nn.Linear(weather_d_model, weather_emb_dim),
                nn.LayerNorm(weather_emb_dim),
            )
            self.weather_encoder = None
            self.weather_seq_dim = weather_d_model

        # ---------- Token projections for cross-attention ----------
        self.geno_seq_proj = nn.Linear(self.geno_encoder.out_channels, hidden_dim)
        self.weather_seq_proj = nn.Linear(self.weather_seq_dim, hidden_dim)

        self.geno_seq_norm = nn.LayerNorm(hidden_dim)
        self.weather_seq_norm = nn.LayerNorm(hidden_dim)

        # ---------- Bidirectional cross-attention ----------
        self.cross_attn_g2w = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=cross_attn_heads,
            dropout=predictor_dropout, batch_first=True,
        )
        self.norm_g2w = nn.LayerNorm(hidden_dim)

        self.cross_attn_w2g = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=cross_attn_heads,
            dropout=predictor_dropout, batch_first=True,
        )
        self.norm_w2g = nn.LayerNorm(hidden_dim)

        # ---------- Predictor ----------
        # g2w_vec (2H, mean+max) + w2g_vec (2H) + interaction (2H) = 6H
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim * 6, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(predictor_dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    # ------------------------------------------------------------------
    def _encode_weather_seq(self, weather, weather_mask, env_idx):
        """
        Returns:
            seq:        [B, T, weather_seq_dim]
            mask:       [B, T]  (1=observed, 0=padding)
            pooled_emb: [B, weather_emb_dim]   for auxiliary output only
        """
        if self.mode == "weather":
            if weather is None or weather_mask is None:
                raise ValueError("weather and weather_mask must be provided when mode='weather'.")
            seq, mask = self.weather_encoder.forward_seq(weather, weather_mask)
            pooled = masked_mean_max_pooling(seq, mask)
            pooled_emb = self.weather_encoder.norm(self.weather_encoder.proj(pooled))
            return seq, mask, pooled_emb
        else:
            if env_idx is None:
                raise ValueError("env_idx must be provided when mode='env_embedding'.")
            env_tok = self.env_embedding(env_idx)              # [B, E]
            env_tok = self.env_mlp(env_tok)                    # [B, d_model]
            seq = env_tok.unsqueeze(1)                         # [B, 1, d_model]
            mask = torch.ones(seq.size(0), 1, device=seq.device)
            pooled_emb = self.env_pooled_proj(env_tok)         # [B, weather_emb_dim]
            return seq, mask, pooled_emb

    # ------------------------------------------------------------------
    def forward(self, geno, weather=None, weather_mask=None, env_idx=None):
        # Encode marker and weather sequences.
        geno_seq = self.geno_encoder.forward_seq(geno)         # [B, Lg, Cg]
        weather_seq, w_mask, weather_pooled = self._encode_weather_seq(
            weather, weather_mask, env_idx
        )                                                       # [B, Lw, Dw], [B, Lw]

        # Project both sequences into a common space.
        g = self.geno_seq_norm(self.geno_seq_proj(geno_seq))     # [B, Lg, H]
        w = self.weather_seq_norm(self.weather_seq_proj(weather_seq))  # [B, Lw, H]

        w_key_padding = (w_mask == 0)  # True marks padding

        # Add a residual connection and layer normalization in each direction.
        # Genotype queries attend to weather tokens.
        g2w_attn, _ = self.cross_attn_g2w(
            query=g, key=w, value=w,
            key_padding_mask=w_key_padding,
        )
        g2w = self.norm_g2w(g + g2w_attn)                       # [B, Lg, H]

        # Weather queries attend to genotype tokens.
        w2g_attn, _ = self.cross_attn_w2g(
            query=w, key=g, value=g,
            key_padding_mask=None,                              # Genotype tokens have no padding.
        )
        w2g = self.norm_w2g(w + w2g_attn)                       # [B, Lw, H]

        # Pool each sequence using the masked mean and maximum.
        g_mask = torch.ones(g2w.size(0), g2w.size(1), device=g2w.device)
        g2w_vec = masked_mean_max_pooling(g2w, g_mask)          # [B, 2H]
        w2g_vec = masked_mean_max_pooling(w2g, w_mask)          # [B, 2H]
        interaction = g2w_vec * w2g_vec                         # [B, 2H]

        fused = torch.cat([g2w_vec, w2g_vec, interaction], dim=-1)  # [B, 6H]
        pred = self.predictor(fused).squeeze(-1)

        # Keep this second pass to preserve the training-time BatchNorm updates.
        geno_emb = self.geno_encoder(geno)
        return pred, {
            "geno_emb": geno_emb,
            "weather_emb": weather_pooled,
            "interaction": interaction,
            "fused_emb": fused,
        }


def suggest_geno_encoder_config(seq_len: int) -> dict:
    if seq_len < 5_000:
        hidden, strides, pool, emb = (8, 16),                    (2, 2),             4,  16
    elif seq_len < 20_000:
        hidden, strides, pool, emb = (16, 32),                   (2, 2),             4,  32
    elif seq_len < 50_000:
        hidden, strides, pool, emb = (16, 32, 64),               (2, 2, 2),          8,  64
    elif seq_len < 100_000:
        hidden, strides, pool, emb = (16, 32, 64, 96),           (2, 2, 2, 2),       8,  96
    elif seq_len < 200_000:
        hidden, strides, pool, emb = (16, 32, 64, 96),           (2, 2, 2, 4),       8,  96
    elif seq_len < 300_000:
        hidden, strides, pool, emb = (16, 32, 64, 96, 128),      (2, 2, 2, 2, 2),    16, 128
    elif seq_len < 500_000:
        hidden, strides, pool, emb = (16, 32, 64, 96, 128),      (2, 2, 2, 2, 4),    16, 128
    elif seq_len < 1_000_000:
        hidden, strides, pool, emb = (16, 32, 64, 96, 128, 128), (2, 2, 2, 2, 4, 4), 16, 128
    else:
        hidden, strides, pool, emb = (16, 32, 64, 96, 128, 128), (2, 2, 2, 4, 4, 4), 32, 128

    return {
        "geno_hidden_channels": hidden,
        "geno_strides":         strides,
        "input_pool_kernel":    pool,
        "geno_emb_dim":         emb,
    }


def suggest_weather_encoder_config(num_weather_features: int, max_days: int) -> dict:
    if num_weather_features <= 5:
        d_model, nhead = 8, 2
    elif num_weather_features <= 15:
        d_model, nhead = 16, 4
    elif num_weather_features <= 30:
        d_model, nhead = 32, 4
    else:
        d_model, nhead = 64, 8

    if max_days <= 60:
        num_layers = 1
    elif max_days <= 365:
        num_layers = 2
    else:
        num_layers = 4

    return {
        "weather_d_model":          d_model,
        "weather_nhead":            nhead,
        "weather_num_layers":       num_layers,
        "weather_dim_feedforward":  d_model * 2,
        "weather_emb_dim":          d_model,
    }


def suggest_fusion_config(geno_emb_dim: int, weather_emb_dim: int) -> dict:
    total = geno_emb_dim + weather_emb_dim
    if total <= 64:
        hidden_dim = 64
    elif total <= 128:
        hidden_dim = 128
    else:
        hidden_dim = 256

    return {"hidden_dim": hidden_dim}


def model_config(marker_count, feature_count, max_days):
    """Use the panel-dependent dimensions of the weather model."""
    geno = suggest_geno_encoder_config(marker_count)
    weather = suggest_weather_encoder_config(feature_count, max_days)
    fusion = suggest_fusion_config(geno["geno_emb_dim"], weather["weather_emb_dim"])
    return dict(mode="weather", weather_in_dim=feature_count, max_days=max_days,
                **geno, **weather, **fusion)
