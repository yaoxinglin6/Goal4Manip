"""TI2V variant: first frame (+ optional Stage 1 goal frames) as clean conditioning latents."""

from __future__ import annotations

import torch

from openwam.model.video_backbone.wan import encode as wan_encode
from openwam.model.video_backbone.wan.variants.base import WanVariant


class TI2VVariant(WanVariant):
    """wan22_ti2v_5b. ``latent[0..K]`` are encoded clean conditioning frames;
    ``seperated_timestep`` pins t=0 on clean prefix tokens and the loss skips them."""

    needs_first_frame_skip = True

    def build_train_conditioning(self, bb, *, input_latents, ref_images, device, dtype, **kw) -> dict:
        has_ref = ref_images is not None and ref_images[0] is not None
        if not has_ref:
            return {}

        first_refs = [r if isinstance(r, (list, tuple)) else [r] for r in ref_images]
        num_extra_goals = len(first_refs[0]) - 1
        if num_extra_goals <= 0:
            return {
                "first_frame_latents": input_latents[:, :, 0:1].clone(),
                "fuse_vae_embedding_in_latents": True,
            }

        # Encode all B * K goal frames as 1-frame clips in a single batched VAE forward pass
        B = input_latents.shape[0]
        flat_goal_tensors = []
        for b_idx in range(B):
            if len(first_refs[b_idx]) - 1 != num_extra_goals:
                raise ValueError("All samples in batch must carry the same number of goal images.")
            for g_img in first_refs[b_idx][1:]:
                flat_goal_tensors.append(
                    wan_encode.preprocess_video([g_img], encoder=bb.video_encoder, dtype=bb.dtype, device=bb.device)
                )
        stacked_goals = torch.cat(flat_goal_tensors, dim=0)  # (B * K, 3, 1, H, W)
        goal_lats = wan_encode.encode_video(stacked_goals, vae=bb.vae, encoder=bb.video_encoder).to(
            dtype=dtype, device=device
        )  # (B * K, C, 1, H_lat, W_lat)
        _, c_dim, _, h_lat, w_lat = goal_lats.shape
        goal_lats = goal_lats.view(B, num_extra_goals, c_dim, h_lat, w_lat).permute(0, 2, 1, 3, 4).contiguous()

        clean_prefix = torch.cat([input_latents[:, :, 0:1], goal_lats], dim=2)  # (B, C, 1+K, H_lat, W_lat)
        ext_input_latents = torch.cat([clean_prefix, input_latents[:, :, 1:]], dim=2)
        return {
            "input_latents": ext_input_latents,
            "first_frame_latents": clean_prefix.clone(),
            "num_clean_prefix_frames": 1 + num_extra_goals,
            "fuse_vae_embedding_in_latents": True,
        }
