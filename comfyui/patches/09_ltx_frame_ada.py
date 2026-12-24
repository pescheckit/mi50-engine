# LTX-2.5 AV block: the video ada values (shift/scale/gate) are per frame, but get_ada_values expanded each one to a
# [B, tokens, 4096] copy before use: 9 per block from the video timestep, 4+4 from the a2v/v2a scale/shift timestep
# (of which each branch used only 2) and the a2v gate. At 896x512 stage 2 that is ~1 GB written and read again per
# block. Keep them [B, F, 1, D] and apply them to the stream viewed as [B, F, P, D]: comfy-kitchen's rms_adaln reads
# a broadcast scale/shift row per token group (the same per-row arithmetic), and addcmul_/mul compute the same
# per-element expression on broadcast operands, so the output is bitwise identical. The a2v/v2a branches now compute
# only the two values they use. Audio and training paths are unchanged. Fails the build if upstream changes.
import hashlib

p = "/comfyui/comfy/ldm/lightricks/av_model.py"
s = open(p).read()
start = "    def _apply_text_cross_attention(\n"
end = "        return vx, ax\n"
assert s.count(start) == 1, "av_model.py _apply_text_cross_attention changed upstream"
a = s.index(start)
b = s.index(end, a) + len(end)
assert hashlib.sha256(s[a:b].encode()).hexdigest() == "ad28cd6859c81d74589f917cb33031ae5d27fc49c2d76fe3a68abe02aabe1075", \
    "BasicAVTransformerBlock._apply_text_cross_attention/forward changed upstream"
NEW_BLOCK = r'''    def _frame_ada(self, scale_shift_table, x, timestep, indices=slice(None, None)):
        """Ada values of a per-frame CompressedTimestep, shaped [B, F, 1, D] to broadcast over x viewed as
        [B, F, P, D], instead of expanded to [B, F*P, D] copies. Returns (frame_shape, values); frame_shape is
        None (and values are get_ada_values') when x or the timestep do not have that layout."""
        if (comfy.model_management.in_training or not isinstance(timestep, CompressedTimestep)
                or timestep.patches_per_frame == 1 or not x.is_contiguous() or x.dim() != 3
                or x.shape[1] != timestep.num_frames * timestep.patches_per_frame):
            return None, self.get_ada_values(scale_shift_table, x.shape[0], timestep, indices)
        b = x.shape[0]
        num_ada_params = scale_shift_table.shape[0]
        # the same additions as CompressedTimestep.expand_for_computation, without the spatial expand
        frame_reshaped = timestep.data.reshape(b, timestep.num_frames, num_ada_params, -1)[:, :, indices, :]
        table_values = scale_shift_table[indices].unsqueeze(0).unsqueeze(0).to(
            device=timestep.data.device, dtype=timestep.data.dtype
        )
        frame_ada = (table_values + frame_reshaped).unbind(dim=2)
        frame_shape = (b, timestep.num_frames, timestep.patches_per_frame, x.shape[-1])
        return frame_shape, tuple(v.unsqueeze(2) for v in frame_ada)

    def _apply_text_cross_attention(
        self, x, context, attn, scale_shift_table, prompt_scale_shift_table,
        timestep, prompt_timestep, attention_mask, transformer_options,
    ):
        """Apply text cross-attention, with optional ADaLN modulation."""
        if self.cross_attention_adaln:
            frame_shape, (shift_q, scale_q, gate) = self._frame_ada(
                scale_shift_table, x, timestep, slice(6, 9)
            )
            return apply_cross_attention_adaln(
                x, context, attn, shift_q, scale_q, gate,
                prompt_scale_shift_table, prompt_timestep,
                attention_mask, transformer_options, frame_shape=frame_shape,
            )
        return attn(
            comfy.ldm.common_dit.rms_norm(x), context=context,
            mask=attention_mask, transformer_options=transformer_options,
        )

    def forward(
        self, x: Tuple[torch.Tensor, torch.Tensor], v_context=None, a_context=None, attention_mask=None, v_timestep=None, a_timestep=None,
        v_pe=None, a_pe=None, v_cross_pe=None, a_cross_pe=None, v_cross_scale_shift_timestep=None, a_cross_scale_shift_timestep=None,
        v_cross_gate_timestep=None, a_cross_gate_timestep=None, transformer_options=None, self_attention_mask=None,
        v_prompt_timestep=None, a_prompt_timestep=None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        run_vx = transformer_options.get("run_vx", True)
        run_ax = transformer_options.get("run_ax", True)

        vx, ax = x
        run_ax = run_ax and ax.numel() > 0
        run_a2v = run_vx and transformer_options.get("a2v_cross_attn", True) and ax.numel() > 0
        run_v2a = run_ax and transformer_options.get("v2a_cross_attn", True)

        # video
        if run_vx:
            # video self-attention
            fs, (vshift_msa, vscale_msa) = self._frame_ada(self.scale_shift_table, vx, v_timestep, slice(0, 2))
            if comfy.model_management.in_training:
                norm_vx = comfy.ldm.common_dit.rms_norm(vx) * (1 + vscale_msa) + vshift_msa
            else:
                norm_vx = _w3_rms_adaln(vx, vscale_msa, vshift_msa, fs)
            del vshift_msa, vscale_msa
            attn1_out = self.attn1(norm_vx, pe=v_pe, mask=self_attention_mask, transformer_options=transformer_options)
            del norm_vx
            # video cross-attention
            fs, (vgate_msa,) = self._frame_ada(self.scale_shift_table, vx, v_timestep, slice(2, 3))
            _w3_addcmul_(vx, attn1_out, vgate_msa, fs)
            del vgate_msa, attn1_out
            vx.add_(self._apply_text_cross_attention(
                vx, v_context, self.attn2, self.scale_shift_table,
                getattr(self, 'prompt_scale_shift_table', None),
                v_timestep, v_prompt_timestep, attention_mask, transformer_options,)
            )

        # audio
        if run_ax:
            # audio self-attention
            ashift_msa, ascale_msa = (self.get_ada_values(self.audio_scale_shift_table, ax.shape[0], a_timestep, slice(0, 2)))
            norm_ax = comfy.ldm.common_dit.rms_norm(ax) * (1 + ascale_msa) + ashift_msa
            del ashift_msa, ascale_msa
            attn1_out = self.audio_attn1(norm_ax, pe=a_pe, transformer_options=transformer_options)
            del norm_ax
            # audio cross-attention
            agate_msa = self.get_ada_values(self.audio_scale_shift_table, ax.shape[0], a_timestep, slice(2, 3))[0]
            ax.addcmul_(attn1_out, agate_msa)
            del agate_msa, attn1_out
            ax.add_(self._apply_text_cross_attention(
                ax, a_context, self.audio_attn2, self.audio_scale_shift_table,
                getattr(self, 'audio_prompt_scale_shift_table', None),
                a_timestep, a_prompt_timestep, attention_mask, transformer_options,)
            )

        # video - audio cross attention.
        if run_a2v or run_v2a:
            ax_norm3 = comfy.ldm.common_dit.rms_norm(ax)

            # audio to video cross attention
            if run_a2v:
                scale_ca_audio_hidden_states_a2v, shift_ca_audio_hidden_states_a2v = self.get_ada_values(
                    self.scale_shift_table_a2v_ca_audio[:4, :], ax.shape[0], a_cross_scale_shift_timestep)[:2]
                # only the two of the four video values this branch uses
                fs, (scale_ca_video_hidden_states_a2v_v, shift_ca_video_hidden_states_a2v_v) = self._frame_ada(
                    self.scale_shift_table_a2v_ca_video[:4, :], vx, v_cross_scale_shift_timestep, slice(0, 2))

                if comfy.model_management.in_training:
                    vx_scaled = comfy.ldm.common_dit.rms_norm(vx) * (1 + scale_ca_video_hidden_states_a2v_v) + shift_ca_video_hidden_states_a2v_v
                else:
                    vx_scaled = _w3_rms_adaln(vx, scale_ca_video_hidden_states_a2v_v, shift_ca_video_hidden_states_a2v_v, fs)
                ax_scaled = ax_norm3 * (1 + scale_ca_audio_hidden_states_a2v) + shift_ca_audio_hidden_states_a2v
                del scale_ca_video_hidden_states_a2v_v, shift_ca_video_hidden_states_a2v_v, scale_ca_audio_hidden_states_a2v, shift_ca_audio_hidden_states_a2v

                a2v_out = self.audio_to_video_attn(vx_scaled, context=ax_scaled, pe=v_cross_pe, k_pe=a_cross_pe, transformer_options=transformer_options)
                del vx_scaled, ax_scaled

                fs, (gate_out_a2v,) = self._frame_ada(self.scale_shift_table_a2v_ca_video[4:, :], vx, v_cross_gate_timestep)
                _w3_addcmul_(vx, a2v_out, gate_out_a2v, fs)
                del gate_out_a2v, a2v_out

            # video to audio cross attention
            if run_v2a:
                scale_ca_audio_hidden_states_v2a, shift_ca_audio_hidden_states_v2a = self.get_ada_values(
                    self.scale_shift_table_a2v_ca_audio[:4, :], ax.shape[0], a_cross_scale_shift_timestep)[2:4]
                fs, (scale_ca_video_hidden_states_v2a, shift_ca_video_hidden_states_v2a) = self._frame_ada(
                    self.scale_shift_table_a2v_ca_video[:4, :], vx, v_cross_scale_shift_timestep, slice(2, 4))

                ax_scaled = ax_norm3 * (1 + scale_ca_audio_hidden_states_v2a) + shift_ca_audio_hidden_states_v2a
                if comfy.model_management.in_training:
                    vx_scaled = comfy.ldm.common_dit.rms_norm(vx) * (1 + scale_ca_video_hidden_states_v2a) + shift_ca_video_hidden_states_v2a
                else:
                    vx_scaled = _w3_rms_adaln(vx, scale_ca_video_hidden_states_v2a, shift_ca_video_hidden_states_v2a, fs)
                del scale_ca_video_hidden_states_v2a, shift_ca_video_hidden_states_v2a, scale_ca_audio_hidden_states_v2a, shift_ca_audio_hidden_states_v2a

                v2a_out = self.video_to_audio_attn(ax_scaled, context=vx_scaled, pe=a_cross_pe, k_pe=v_cross_pe, transformer_options=transformer_options)
                del ax_scaled, vx_scaled

                gate_out_v2a = self.get_ada_values(self.scale_shift_table_a2v_ca_audio[4:, :], ax.shape[0], a_cross_gate_timestep)[0]
                ax.addcmul_(v2a_out, gate_out_v2a)
                del gate_out_v2a, v2a_out


        # video feedforward
        if run_vx:
            fs, (vshift_mlp, vscale_mlp) = self._frame_ada(self.scale_shift_table, vx, v_timestep, slice(3, 5))
            if comfy.model_management.in_training:
                vx_scaled = comfy.ldm.common_dit.rms_norm(vx) * (1 + vscale_mlp) + vshift_mlp
            else:
                vx_scaled = _w3_rms_adaln(vx, vscale_mlp, vshift_mlp, fs)
            del vshift_mlp, vscale_mlp

            ff_out = self.ff(vx_scaled)
            del vx_scaled

            fs, (vgate_mlp,) = self._frame_ada(self.scale_shift_table, vx, v_timestep, slice(5, 6))
            _w3_addcmul_(vx, ff_out, vgate_mlp, fs)
            del vgate_mlp, ff_out

        # audio feedforward
        if run_ax:
            ashift_mlp, ascale_mlp = self.get_ada_values(self.audio_scale_shift_table, ax.shape[0], a_timestep, slice(3, 5))
            ax_scaled = comfy.ldm.common_dit.rms_norm(ax) * (1 + ascale_mlp) + ashift_mlp
            del ashift_mlp, ascale_mlp

            ff_out = self.audio_ff(ax_scaled)
            del ax_scaled

            agate_mlp = self.get_ada_values(self.audio_scale_shift_table, ax.shape[0], a_timestep, slice(5, 6))[0]
            ax.addcmul_(ff_out, agate_mlp)
            del agate_mlp, ff_out

        return vx, ax
'''
s = s[:a] + NEW_BLOCK + s[b:]

helpers_anchor = "\nclass BasicAVTransformerBlock(nn.Module):\n"
helpers = """

def _w3_rms_adaln(x, scale, shift, frame_shape):
    # frame_shape: x viewed as [B, F, P, D] with scale/shift [B, F, 1, D]
    if frame_shape is None:
        return comfy.quant_ops.ck.rms_adaln(x, scale, shift)
    return comfy.quant_ops.ck.rms_adaln(x.view(frame_shape), scale, shift).view(x.shape)


def _w3_addcmul_(x, t, gate, frame_shape):
    if frame_shape is None:
        x.addcmul_(t, gate)
    else:
        x.view(frame_shape).addcmul_(t.reshape(frame_shape), gate)

""" + helpers_anchor
assert s.count(helpers_anchor) == 1, "BasicAVTransformerBlock moved upstream"
s = s.replace(helpers_anchor, helpers)
open(p, "w").write(s)

p = "/comfyui/comfy/ldm/lightricks/model.py"
s = open(p).read()
pairs = [
    ("""    attention_mask=None, transformer_options={},
):
    \"\"\"Apply cross-attention with ADaLN modulation (shift/scale/gate on Q and KV).
""", """    attention_mask=None, transformer_options={}, frame_shape=None,
):
    \"\"\"Apply cross-attention with ADaLN modulation (shift/scale/gate on Q and KV).
"""),
    ("""    else:
        attn_input = comfy.quant_ops.ck.rms_adaln(x, q_scale, q_shift)
    encoder_hidden_states = context * (1 + scale_kv) + shift_kv
    return attn(attn_input, context=encoder_hidden_states, mask=attention_mask, transformer_options=transformer_options) * q_gate
""", """    elif frame_shape is None:
        attn_input = comfy.quant_ops.ck.rms_adaln(x, q_scale, q_shift)
    else:
        # q_scale/q_shift/q_gate are per frame [B, F, 1, D]; x is viewed as [B, F, P, D]
        attn_input = comfy.quant_ops.ck.rms_adaln(x.view(frame_shape), q_scale, q_shift).view(x.shape)
    encoder_hidden_states = context * (1 + scale_kv) + shift_kv
    out = attn(attn_input, context=encoder_hidden_states, mask=attention_mask, transformer_options=transformer_options)
    if frame_shape is None:
        return out * q_gate
    return (out.reshape(frame_shape) * q_gate).view(x.shape)
"""),
]
for i, (a, b) in enumerate(pairs):
    assert s.count(a) == 1, ("apply_cross_attention_adaln changed upstream", i, s.count(a))
    s = s.replace(a, b)
open(p, "w").write(s)
print("patched LTX-2.5 per-frame ada values")
