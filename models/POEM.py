import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from layers.StandardNorm import Normalize

class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class TemporalEncoderBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):
        attn_in = self.norm1(x)
        attn_out, _ = self.attn(attn_in, attn_in, attn_in, need_weights=False)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x


class LocalDynamicsEncoder(nn.Module):
    def __init__(self, window_len, enc_in, d_model, d_ff, n_heads, e_layers, dropout):
        super().__init__()
        self.value_proj = nn.Linear(enc_in, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, window_len, d_model) * 0.02)
        self.local_conv = nn.Conv1d(
            in_channels=d_model,
            out_channels=d_model,
            kernel_size=3,
            padding=1,
            groups=d_model,
        )
        self.mix_conv = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.blocks = nn.ModuleList(
            [TemporalEncoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(max(1, e_layers))]
        )
        self.out_proj = nn.Linear(d_model * 2, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        x = self.value_proj(x)
        x = x + self.pos_emb[:, : x.size(1), :]

        local = self.local_conv(x.transpose(1, 2))
        local = self.mix_conv(local).transpose(1, 2)
        x = x + local

        for block in self.blocks:
            x = block(x)

        pooled = torch.cat([x.mean(dim=1), x.max(dim=1).values], dim=-1)
        return self.norm(self.out_proj(pooled))


class LocalPhaseCorrectionEstimator(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.window_len = max(2, min(configs.window_len, configs.seq_len))
        default_stride = max(1, self.window_len // 2)
        self.window_stride = max(1, getattr(configs, 'window_stride', default_stride))
        self.num_phase_lanes = configs.window_stride_div
        self.evo_hidden = configs.evo_hidden
        self.phase_flow_clip = float(getattr(configs, 'phase_flow_clip', 6.0))
        self.lane_time_step = float(self.window_stride * max(1, self.num_phase_lanes))
        self.local_dynamics_encoder = LocalDynamicsEncoder(
            window_len=self.window_len,
            enc_in=1,
            d_model=configs.d_model,
            d_ff=configs.d_ff,
            n_heads=configs.n_heads,
            e_layers=configs.e_layers,
            dropout=configs.dropout,
        )
        self.phase_vector_field = nn.Sequential(
            nn.Linear(configs.d_model, max(8, configs.d_model // 2)),
            nn.GELU(),
            nn.Dropout(configs.dropout),
            nn.Linear(max(8, configs.d_model // 2), 1),
        )
        self.repr_to_hidden = nn.Linear(configs.d_model, configs.evo_hidden)
        self.phase_feature_proj = nn.Sequential(
            nn.Linear(5, configs.evo_hidden),
            nn.GELU(),
            nn.Dropout(configs.dropout),
            nn.Linear(configs.evo_hidden, configs.evo_hidden),
        )
        self.phase_state_norm = nn.LayerNorm(configs.evo_hidden)
        self.local_prompt_proj = nn.Sequential(
            nn.Linear(configs.evo_hidden, configs.prompt_dim),
            nn.GELU(),
            nn.Dropout(configs.dropout),
            nn.Linear(configs.prompt_dim, configs.prompt_dim),
        )
        self.local_prompt_norm = nn.LayerNorm(configs.prompt_dim)

    def _split_windows(self, x):
        seq_len = x.size(1)
        if seq_len <= self.window_len:
            return x.unsqueeze(1)

        windows = x.unfold(dimension=1, size=self.window_len, step=self.window_stride)
        return windows.permute(0, 1, 3, 2).contiguous()

    def _integrate_phase_vector_field(self, log_velocity, time_step):
        bounded_log_velocity = torch.clamp(log_velocity, min=-self.phase_flow_clip, max=self.phase_flow_clip)
        phase_velocity = torch.exp(bounded_log_velocity)
        phase_increment = phase_velocity * time_step

        tau = torch.cumsum(phase_increment, dim=1) - phase_increment
        return tau, phase_velocity, bounded_log_velocity

    def _evolve_phase_trajectories(self, window_repr):
        batch_size, num_windows, _ = window_repr.shape
        evo_states = window_repr.new_zeros(batch_size, num_windows, self.evo_hidden)

        for lane_idx in range(self.num_phase_lanes):
            lane_repr = window_repr[:, lane_idx::self.num_phase_lanes, :]
            if lane_repr.size(1) == 0:
                continue

            log_velocity = self.phase_vector_field(lane_repr).squeeze(-1)
            tau, velocity, bounded_log_velocity = self._integrate_phase_vector_field(log_velocity, self.lane_time_step)

            obs_time = (
                torch.arange(lane_repr.size(1), device=lane_repr.device, dtype=lane_repr.dtype)
                .view(1, -1)
                .expand_as(tau)
                * self.lane_time_step
            )
            phase_drift = tau - obs_time
            phase_feature = torch.stack(
                [tau, obs_time, phase_drift, velocity, bounded_log_velocity],
                dim=-1,
            )

            lane_states = self.phase_state_norm(
                self.repr_to_hidden(lane_repr) + self.phase_feature_proj(phase_feature)
            )
            evo_states[:, lane_idx::self.num_phase_lanes, :] = lane_states

        return evo_states

    def split_windows(self, x):
        return self._split_windows(x)

    def forward(self, x):
        batch_size, seq_len, num_channels = x.shape

        channel_sequences = (
            x.permute(0, 2, 1)
            .reshape(batch_size * num_channels, seq_len, 1)
            .contiguous()
        )

        windows = self._split_windows(channel_sequences)
        channel_batch, num_windows, window_len, input_dim = windows.shape
        window_repr = self.local_dynamics_encoder(
            windows.reshape(-1, window_len, input_dim)
        )
        window_repr = window_repr.reshape(channel_batch, num_windows, -1)

        evo_states = self._evolve_phase_trajectories(window_repr)
        local_phase_states = self.local_prompt_norm(self.local_prompt_proj(evo_states))
        global_log_velocity = self.phase_vector_field(window_repr).squeeze(-1)
        tau_windows, phase_velocity, _ = self._integrate_phase_vector_field(
            global_log_velocity,
            float(self.window_stride),
        )
        return local_phase_states, tau_windows, phase_velocity

class PhaseParameterHead(nn.Module):
    def __init__(self, prompt_dim, dropout, delta_max=2.0):
        super().__init__()
        self.delta_max = delta_max
        self.delta_head = nn.Sequential(
            nn.Linear(prompt_dim, prompt_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(prompt_dim, 1),
        )
        self.gate_head = nn.Sequential(
            nn.Linear(prompt_dim, prompt_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(prompt_dim, 1),
        )

    def forward(self, local_phase_states):
        delta = self.delta_max * torch.tanh(self.delta_head(local_phase_states)).squeeze(-1)
        gate = torch.sigmoid(self.gate_head(local_phase_states)).squeeze(-1)
        return delta, gate

class PhaseOffsetHead(nn.Module):
    def __init__(self, prompt_dim, dropout, angle_max=math.pi):
        super().__init__()
        self.angle_max = angle_max
        self.angle_head = nn.Sequential(
            nn.Linear(prompt_dim, prompt_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(prompt_dim, 1),
        )

    def forward(self, local_phase_states):
        return self.angle_max * torch.tanh(self.angle_head(local_phase_states)).squeeze(-1)

class TemporalFeatureEncoder(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.d_model = configs.d_model
        self.seq_len = configs.seq_len
        self.value_proj = nn.Linear(1, configs.d_model)
        self.channel_embed = nn.Parameter(torch.randn(1, 1, configs.d_model) * 0.02)
        self.local_conv = nn.Conv1d(
            in_channels=configs.d_model,
            out_channels=configs.d_model,
            kernel_size=3,
            padding=1,
            groups=configs.d_model,
        )
        self.local_mix = nn.Conv1d(configs.d_model, configs.d_model, kernel_size=1)
        self.local_norm = nn.LayerNorm(configs.d_model)
        self.token_norm = nn.LayerNorm(configs.d_model)
        self.token_mlp = nn.Sequential(
            nn.Linear(self.seq_len, self.seq_len),
            nn.GELU(),
            nn.Dropout(configs.dropout),
            nn.Linear(self.seq_len, self.seq_len),
        )
        self.dropout = nn.Dropout(configs.dropout)

    def _encode_tokens(self, x):
        batch_size, seq_len, num_nodes = x.shape
        hidden = x.permute(0, 2, 1).reshape(batch_size * num_nodes, seq_len, 1)
        hidden = self.value_proj(hidden)
        hidden = hidden + self.channel_embed.expand(batch_size * num_nodes, seq_len, -1)

        conv_in = hidden.transpose(1, 2)
        local = self.local_mix(F.gelu(self.local_conv(conv_in))).transpose(1, 2)
        hidden = hidden + self.dropout(F.gelu(self.local_norm(local)))

        token_hidden = self.token_norm(hidden).transpose(1, 2)
        token_hidden = self.token_mlp(token_hidden).transpose(1, 2)
        hidden = hidden + self.dropout(token_hidden)

        return hidden, batch_size, seq_len, num_nodes

    def extract_features(self, x):
        hidden, batch_size, seq_len, num_nodes = self._encode_tokens(x)
        return hidden.reshape(batch_size, num_nodes, seq_len, self.d_model).permute(0, 2, 1, 3).contiguous()

class PhaseGuidedSO2FeatureRotation(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, hidden, angle):
        rotate_dim = (hidden.size(-1) // 2) * 2
        if rotate_dim == 0:
            return hidden

        half = rotate_dim // 2
        real = hidden[..., :half]
        imag = hidden[..., half:rotate_dim]

        cos_angle = torch.cos(angle).unsqueeze(-1)
        sin_angle = torch.sin(angle).unsqueeze(-1)

        rotated_real = real * cos_angle - imag * sin_angle
        rotated_imag = real * sin_angle + imag * cos_angle
        rotated_main = torch.cat([rotated_real, rotated_imag], dim=-1)

        if rotate_dim < hidden.size(-1):
            rotated_main = torch.cat([rotated_main, hidden[..., rotate_dim:]], dim=-1)

        return rotated_main

class PhaseCorrectedTemporalPredictor(nn.Module):
    def __init__(self, seq_len, dropout, mlp_layer=1):
        super().__init__()
        self.num_layers = max(1, int(mlp_layer))
        self.mlps = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(seq_len, seq_len),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(seq_len, seq_len),
                )
                for _ in range(self.num_layers)
            ]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(seq_len) for _ in range(self.num_layers)])

    def forward(self, x):
        # x: [B, seq_len, N, d_model]
        temporal = x.permute(0, 2, 3, 1)
        for mlp, norm in zip(self.mlps, self.norms):
            temporal = norm(mlp(temporal) + temporal)
        return temporal.permute(0, 3, 1, 2).contiguous()


class ForecastHorizonProjection(nn.Module):
    def __init__(self, seq_len, pred_len, channel_ind, enc_in):
        super().__init__()
        self.channel_ind = int(channel_ind)
        self.enc_in = int(enc_in)

        if self.channel_ind == 1:
            self.pred_heads = nn.ModuleList([nn.Linear(seq_len, pred_len) for _ in range(self.enc_in)])
        else:
            self.pred_head = nn.Linear(seq_len, pred_len)

    def forward(self, x):
        # x: [B, seq_len, N, d_model]
        temporal = x.permute(0, 2, 3, 1)
        if self.channel_ind == 1:
            pred = torch.stack(
                [head(temporal[:, idx, ...]) for idx, head in enumerate(self.pred_heads)],
                dim=1,
            )
        else:
            pred = self.pred_head(temporal)

        # Back to [B, pred_len, N, d_model]
        return pred.permute(0, 3, 1, 2).contiguous()


class ForecastDecoder(nn.Module):
    def __init__(self, d_model, channel_ind, enc_in):
        super().__init__()
        self.channel_ind = int(channel_ind)
        self.enc_in = int(enc_in)

        if self.channel_ind == 1:
            self.value_heads = nn.ModuleList([nn.Linear(d_model, 1) for _ in range(self.enc_in)])
        else:
            self.value_head = nn.Linear(d_model, 1)

    def forward(self, x):
        # x: [B, pred_len, N, d_model]
        if self.channel_ind == 1:
            value = torch.stack(
                [head(x[:, :, idx, :]) for idx, head in enumerate(self.value_heads)],
                dim=2,
            )
        else:
            value = self.value_head(x)

        # [B, pred_len, N, 1] -> [B, pred_len, N]
        return value.squeeze(-1)


class DirectionalPhaseIncrementAttention(nn.Module):
    def __init__(self, d_mark, kappa_init=None, eps=1e-6):
        super().__init__()
        self.query_proj = nn.LazyLinear(d_mark)
        self.key_proj = nn.LazyLinear(d_mark)
        if kappa_init is None:
            kappa_init = 1.0 / math.sqrt(max(1, d_mark))
        kappa_init = float(max(kappa_init, 1e-4))
        self.kappa_raw = nn.Parameter(torch.tensor(math.log(math.expm1(kappa_init)), dtype=torch.float32))
        self.eps = float(eps)

    def _positive_kappa(self):
        return F.softplus(self.kappa_raw) + self.eps

    @staticmethod
    def _phase_delta(phase_sequence):
        return phase_sequence[:, 1:, ...] - phase_sequence[:, :-1, ...]

    def forward(self, x_mark_enc, x_mark_dec_future, phase_sequence):
        query = self.query_proj(x_mark_dec_future)
        key = self.key_proj(x_mark_enc)

        hist_len = min(key.size(1), phase_sequence.size(1))
        if hist_len <= 1:
            empty_prediction = phase_sequence.new_zeros(
                x_mark_dec_future.size(0),
                x_mark_dec_future.size(1),
                phase_sequence.size(2),
            )
            return empty_prediction

        key = key[:, 1:hist_len, :]
        phase_delta = self._phase_delta(phase_sequence[:, :hist_len, :])

        query = F.normalize(query, p=2, dim=-1, eps=self.eps)
        key = F.normalize(key, p=2, dim=-1, eps=self.eps)

        cosine_scores = torch.matmul(query, key.transpose(1, 2))
        attention_scores = self._positive_kappa().to(dtype=cosine_scores.dtype) * cosine_scores
        attention_weights = torch.softmax(attention_scores, dim=-1)

        future_delta = torch.einsum("bhl,blc->bhc", attention_weights, phase_delta)
        return future_delta

class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.task_name = configs.task_name
        self.enc_in = configs.enc_in
        self.channel_ind = int(getattr(configs, 'channel_ind', 0))
        self.mlp_layer = max(1, int(getattr(configs, 'mlp_layer', 1)))
        self.window_len = max(2, min(configs.window_len, configs.seq_len))
        self.window_stride = max(1, getattr(configs, 'window_stride', max(1, configs.window_len // 2)))
        self.normalize = Normalize(self.enc_in, affine=True)
        self.local_phase_correction_estimator = LocalPhaseCorrectionEstimator(configs)
        self.phase_offset_head = PhaseOffsetHead(
            prompt_dim=configs.prompt_dim,
            dropout=configs.dropout,
        )
        self.temporal_feature_encoder = TemporalFeatureEncoder(configs)
        self.phase_guided_so2_feature_rotation = PhaseGuidedSO2FeatureRotation()
        self.phase_restoration = self.phase_guided_so2_feature_rotation
        self.phase_corrected_temporal_predictor = PhaseCorrectedTemporalPredictor(
            seq_len=configs.seq_len,
            dropout=configs.dropout,
            mlp_layer=self.mlp_layer,
        )
        self.forecast_horizon_projection = ForecastHorizonProjection(
            seq_len=configs.seq_len,
            pred_len=configs.pred_len,
            channel_ind=self.channel_ind,
            enc_in=self.enc_in,
        )
        self.forecast_decoder = ForecastDecoder(
            d_model=configs.d_model,
            channel_ind=self.channel_ind,
            enc_in=self.enc_in,
        )
        self.phase_mark_dim = int(
            getattr(configs, 'phase_mark_dim', getattr(configs, 'd_mark', max(8, configs.d_model // 2)))
        )
        self.directional_phase_increment_attention = DirectionalPhaseIncrementAttention(
            d_mark=self.phase_mark_dim,
            kappa_init=getattr(configs, 'dpia_kappa_init', None),
        )

    def _window_starts(self, seq_len, num_windows):
        return [idx * self.window_stride for idx in range(num_windows)]

    @staticmethod
    def _restore_channelwise_phase(flat_phase, batch_size, num_channels):
        return (
            flat_phase.reshape(batch_size, num_channels, -1)
            .permute(0, 2, 1)
            .contiguous()
        )

    @staticmethod
    def _unwrap_circular_sequence(wrapped_phase):
        raw_delta = wrapped_phase[:, 1:] - wrapped_phase[:, :-1]
        circular_delta = torch.atan2(torch.sin(raw_delta), torch.cos(raw_delta))
        return torch.cat(
            [
                wrapped_phase[:, :1],
                wrapped_phase[:, :1] + torch.cumsum(circular_delta, dim=1),
            ],
            dim=1,
        )

    def _fuse_propagated_window_phase(
        self,
        window_angle,
        tau_windows,
        phase_velocity,
        seq_len,
        dtype,
    ):

        channel_batch, num_windows = window_angle.shape
        sin_sum = tau_windows.new_zeros(channel_batch, seq_len)
        cos_sum = tau_windows.new_zeros(channel_batch, seq_len)
        counts = tau_windows.new_zeros(channel_batch, seq_len)
        starts = self._window_starts(seq_len, num_windows)

        angle_scale = 2.0 * math.pi / max(1.0, float(self.window_len))

        for idx, start in enumerate(starts):
            end = min(start + self.window_len, seq_len)
            span = end - start
            if span <= 0:
                continue

            local_offset = torch.arange(
                span,
                device=tau_windows.device,
                dtype=tau_windows.dtype,
            ).view(1, -1)
            physical_time = local_offset + float(start)

            tau_at_t = (
                tau_windows[:, idx : idx + 1]
                + phase_velocity[:, idx : idx + 1] * local_offset
            )

            phase_candidate = (
                window_angle[:, idx : idx + 1]
                + angle_scale * (tau_at_t - physical_time)
            )

            sin_sum[:, start:end] += torch.sin(phase_candidate)
            cos_sum[:, start:end] += torch.cos(phase_candidate)
            counts[:, start:end] += 1.0

        mean_sin = sin_sum / counts
        mean_cos = cos_sum / counts
        wrapped_phase = torch.atan2(mean_sin, mean_cos)
        phase_sequence = self._unwrap_circular_sequence(wrapped_phase)
        return phase_sequence.to(dtype=dtype)

    @staticmethod
    def _prepare_future_time_marks(x_mark_dec, pred_len):
        return x_mark_dec[:, -pred_len:, :]

    def _predict_future_phase_by_attention(self, phase_sequence, x_mark_enc, x_mark_dec, pred_len):
        future_marks = self._prepare_future_time_marks(x_mark_dec, pred_len)
        future_phase_delta = self.directional_phase_increment_attention(
            x_mark_enc=x_mark_enc,
            x_mark_dec_future=future_marks,
            phase_sequence=phase_sequence,
        )
        return phase_sequence[:, -1:, ...] + torch.cumsum(future_phase_delta, dim=1)

    def forecast(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None):
        x_enc = self.normalize(x_enc, 'norm')

        batch_size, _, num_channels = x_enc.shape

        local_phase_states, tau_windows, phase_velocity = self.local_phase_correction_estimator(x_enc)
        window_angle = self.phase_offset_head(local_phase_states)

        phase_angle_flat = self._fuse_propagated_window_phase(
            window_angle,
            tau_windows,
            phase_velocity,
            x_enc.size(1),
            x_enc.dtype,
        )

        phase_angle_history = self._restore_channelwise_phase(
            phase_angle_flat,
            batch_size,
            num_channels,
        )

        physical_latent_states = self.temporal_feature_encoder.extract_features(x_enc)

        canonical_states = self.phase_guided_so2_feature_rotation(
            physical_latent_states,
            -phase_angle_history,
        )
        evolved_canonical_states = self.phase_corrected_temporal_predictor(canonical_states)
        predicted_canonical_future = self.forecast_horizon_projection(evolved_canonical_states)

        pred_len = predicted_canonical_future.size(1)

        phase_angle_future = self._predict_future_phase_by_attention(
            phase_angle_history,
            x_mark_enc,
            x_mark_dec,
            pred_len,
        )

        restored_future_features = self.phase_restoration(
            predicted_canonical_future,
            phase_angle_future,
        )

        # [B, pred_len, N, d_model] -> [B, pred_len, N]
        outputs = self.forecast_decoder(restored_future_features)

        outputs = self.normalize(outputs, 'denorm')
        return outputs

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        if self.task_name == 'long_term_forecast':
            return self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
        return None
