#include "tiny_mstcn_int8.h"
#include <math.h>
#include <stddef.h>

static inline int32_t requant_s64(int64_t acc, int32_t mult, int8_t rshift) {
  int64_t prod = acc * (int64_t)mult;
  if (rshift > 0) {
    int64_t half = (int64_t)1 << (rshift - 1);
    return (int32_t)((prod + half) >> rshift);
  }
  return (int32_t)(prod << (-rshift));
}

static inline uint8_t clamp_u8(int32_t v) {
  if (v < 0) return 0;
  if (v > 255) return 255;
  return (uint8_t)v;
}

static inline int8_t clamp_s8_sym(int32_t v) {
  if (v < -127) return -127;
  if (v > 127) return 127;
  return (int8_t)v;
}

/* Stem: Conv1d(7 -> d1, k=3, stride=2, pad=1), int8 input -> uint8 ReLU6 output */
static void conv1d_stem_s8_u8(
    const int8_t *x, int oc,
    const int8_t *w, const int32_t *b, const int32_t *m, const int8_t *r,
    uint8_t *out) {
  for (int c = 0; c < oc; c++) {
    const int8_t *wc = w + c * (MSTCN_IN_CH * 3);
    int32_t bc = b[c], mc = m[c];
    int8_t rc = r[c];
    uint8_t *oc_ptr = out + c * MSTCN_FEAT_LEN;
    for (int t = 0; t < MSTCN_FEAT_LEN; t++) {
      int64_t acc = bc;
      int t0 = t * 2 - 1;
      for (int ic = 0; ic < MSTCN_IN_CH; ic++) {
        const int8_t *xic = x + ic * MSTCN_IN_LEN;
        const int8_t *wic = wc + ic * 3;
        if (t0 >= 0 && t0 < MSTCN_IN_LEN)         acc += (int32_t)xic[t0]     * (int32_t)wic[0];
        if (t0 + 1 >= 0 && t0 + 1 < MSTCN_IN_LEN) acc += (int32_t)xic[t0 + 1] * (int32_t)wic[1];
        if (t0 + 2 >= 0 && t0 + 2 < MSTCN_IN_LEN) acc += (int32_t)xic[t0 + 2] * (int32_t)wic[2];
      }
      oc_ptr[t] = clamp_u8(requant_s64(acc, mc, rc));
    }
  }
}

/* 1x1 Conv: uint8 -> uint8 (ReLU6), optional residual add before clamp */
static void conv1d_1x1_u8_u8(
    const uint8_t *x, int ic, int oc, int T,
    const int8_t *w, const int32_t *b, const int32_t *m, const int8_t *r,
    const uint8_t *residual,
    uint8_t *out) {
  for (int c = 0; c < oc; c++) {
    const int8_t *wc = w + c * ic;
    int32_t bc = b[c], mc = m[c];
    int8_t rc = r[c];
    uint8_t *oc_ptr = out + c * T;
    const uint8_t *res_ptr = residual ? (residual + c * T) : NULL;
    for (int t = 0; t < T; t++) {
      int64_t acc = bc;
      for (int k = 0; k < ic; k++) {
        acc += (int32_t)x[k * T + t] * (int32_t)wc[k];
      }
      int32_t q = requant_s64(acc, mc, rc);
      if (res_ptr) q += (int32_t)res_ptr[t];
      oc_ptr[t] = clamp_u8(q);
    }
  }
}

/* Causal dilated depthwise Conv1d (k=3): uint8 -> uint8 (ReLU6) */
static void conv1d_dw_causal_u8_u8(
    const uint8_t *x, int ch, int T, int dilation, int pad_left,
    const int8_t *w, const int32_t *b, const int32_t *m, const int8_t *r,
    uint8_t *out) {
  for (int c = 0; c < ch; c++) {
    const uint8_t *xc = x + c * T;
    const int8_t *wc = w + c * 3;
    int32_t bc = b[c], mc = m[c];
    int8_t rc = r[c];
    uint8_t *oc_ptr = out + c * T;
    for (int t = 0; t < T; t++) {
      int64_t acc = bc;
      int t0 = t - pad_left;
      int t1 = t0 + dilation;
      int t2 = t1 + dilation;
      if (t0 >= 0 && t0 < T) acc += (int32_t)xc[t0] * (int32_t)wc[0];
      if (t1 >= 0 && t1 < T) acc += (int32_t)xc[t1] * (int32_t)wc[1];
      if (t2 >= 0 && t2 < T) acc += (int32_t)xc[t2] * (int32_t)wc[2];
      oc_ptr[t] = clamp_u8(requant_s64(acc, mc, rc));
    }
  }
}

/* 1x1 Head: uint8 -> float logits */
static void conv1d_1x1_u8_f32(
    const uint8_t *x, int ic, int oc, int T,
    const int8_t *w, const int32_t *b, const float *scale,
    float *out) {
  for (int c = 0; c < oc; c++) {
    const int8_t *wc = w + c * ic;
    int32_t bc = b[c];
    float sc = scale[c];
    float *oc_ptr = out + c * T;
    for (int t = 0; t < T; t++) {
      int64_t acc = bc;
      for (int k = 0; k < ic; k++) {
        acc += (int32_t)x[k * T + t] * (int32_t)wc[k];
      }
      oc_ptr[t] = (float)acc * sc;
    }
  }
}

static void run_stage(
    const uint8_t *x_in, int in_ch, int hidden, int n_classes, int n_layers,
    const int8_t *proj_w, const int32_t *proj_b, const int32_t *proj_m, const int8_t *proj_r,
    const mstcn_ds_block_t *blocks,
    const int8_t *head_w, const int32_t *head_b, const float *head_scale,
    uint8_t *buf_a, uint8_t *buf_b, float *out_logits) {
  const int T = MSTCN_FEAT_LEN;
  /* proj_in -> buf_a */
  conv1d_1x1_u8_u8(x_in, in_ch, hidden, T, proj_w, proj_b, proj_m, proj_r, NULL, buf_a);
  for (int i = 0; i < n_layers; i++) {
    const mstcn_ds_block_t *blk = &blocks[i];
    /* dw: buf_a -> buf_b */
    conv1d_dw_causal_u8_u8(buf_a, hidden, T, blk->dilation, blk->pad_left,
                           blk->dw_w, blk->dw_b, blk->dw_m, blk->dw_r, buf_b);
    /* pw + residual(buf_a) -> buf_a (in-place safe per t? No, use temp? Wait: pw reads buf_b, writes buf_a!) */
    /* Since pw reads buf_b and adds residual buf_a[c*T+t] then writes buf_a[c*T+t], each (c,t) is independent -> 100% safe! */
    conv1d_1x1_u8_u8(buf_b, hidden, hidden, T, blk->pw_w, blk->pw_b, blk->pw_m, blk->pw_r, buf_a, buf_a);
  }
  conv1d_1x1_u8_f32(buf_a, hidden, n_classes, T, head_w, head_b, head_scale, out_logits);
}

int mstcn_infer_int8(
    const mstcn_model_t *m,
    const float *x_in_50x7,
    mstcn_arena_t *arena,
    float *out_logits,
    float *out_probs) {
  const float inv_s_in = 127.0f / 4.0f;
  const int K = m->n_classes;
  const int T = MSTCN_FEAT_LEN;

  /* 1. Normalize & quantize input (50x7 -> 7x50 int8) */
  for (int c = 0; c < MSTCN_IN_CH; c++) {
    float mu = m->ch_mean[c], inv_sd = 1.0f / m->ch_std[c];
    int8_t *dst = arena->x_q + c * MSTCN_IN_LEN;
    for (int t = 0; t < MSTCN_IN_LEN; t++) {
      float v = (x_in_50x7[t * MSTCN_IN_CH + c] - mu) * inv_sd * inv_s_in;
      int32_t q = (int32_t)lrintf(v);
      dst[t] = clamp_s8_sym(q);
    }
  }

  /* 2. Stem -> buf_b (so stage1 proj_in can read buf_b and write buf_a) */
  conv1d_stem_s8_u8(arena->x_q, m->d1, m->stem_w, m->stem_b, m->stem_m, m->stem_r, arena->buf_b);

  /* 3. Stage 1 -> logits1 (K x 25) */
  run_stage(arena->buf_b, m->d1, m->d1, K, m->n_layers1,
            m->s1_proj_w, m->s1_proj_b, m->s1_proj_m, m->s1_proj_r,
            m->s1_blocks, m->s1_head_w, m->s1_head_b, m->s1_head_scale,
            arena->buf_a, arena->buf_b, arena->logits1);

  /* 4. Softmax along K per time step -> probs1_q uint8 [0, 255] */
  for (int t = 0; t < T; t++) {
    float mx = arena->logits1[t];
    for (int c = 1; c < K; c++) {
      float v = arena->logits1[c * T + t];
      if (v > mx) mx = v;
    }
    float sum = 0.0f;
    float exps[MSTCN_MAX_CLS];
    for (int c = 0; c < K; c++) {
      exps[c] = expf(arena->logits1[c * T + t] - mx);
      sum += exps[c];
    }
    float inv_sum = 255.0f / sum;
    for (int c = 0; c < K; c++) {
      arena->probs1_q[c * T + t] = clamp_u8((int32_t)lrintf(exps[c] * inv_sum));
    }
  }

  /* 5. Stage 2 -> logits2 (K x 25) */
  run_stage(arena->probs1_q, K, m->d2, K, m->n_layers2,
            m->s2_proj_w, m->s2_proj_b, m->s2_proj_m, m->s2_proj_r,
            m->s2_blocks, m->s2_head_w, m->s2_head_b, m->s2_head_scale,
            arena->buf_a, arena->buf_b, arena->logits2);

  /* 6. Residual logits1 + logits2 -> tail-focus weighted average */
  int best_c = 0;
  float best_v = -1e30f;
  for (int c = 0; c < K; c++) {
    float acc = 0.0f;
    for (int t = 0; t < T; t++) {
      acc += (arena->logits1[c * T + t] + arena->logits2[c * T + t]) * m->focus_w[t];
    }
    out_logits[c] = acc;
    if (acc > best_v) { best_v = acc; best_c = c; }
  }

  if (out_probs) {
    float sum = 0.0f;
    for (int c = 0; c < K; c++) { out_probs[c] = expf(out_logits[c] - best_v); sum += out_probs[c]; }
    for (int c = 0; c < K; c++) out_probs[c] /= sum;
  }
  return best_c;
}

/* --------------------------------------------------------------------------
 * 4-State Streaming Viterbi + Scratch Event Post-Processor (pure C99, 0 heap)
 * -------------------------------------------------------------------------- */
void mstcn_postproc_init(mstcn_postproc_t *pp) {
  for (int i = 0; i < 4; i++) pp->dp[i] = 0.0f;
  pp->switch_cost    = 3.0f;
  pp->min_mean_prob  = 0.70f;
  pp->merge_gap_ms   = 1000u;
  pp->min_dur_ms     = 1200u;
  pp->start_ms       = 0u;
  pp->last_active_ms = 0u;
  pp->prob_sum       = 0.0f;
  pp->prob_peak      = 0.0f;
  pp->win_cnt        = 0u;
  pp->in_bout        = 0u;
  pp->initialized    = 0u;
}

static int finalize_bout(mstcn_postproc_t *pp, mstcn_event_t *ev_out) {
  if (!pp->in_bout) return 0;
  pp->in_bout = 0u;
  uint32_t dur = (pp->last_active_ms >= pp->start_ms) ? (pp->last_active_ms - pp->start_ms) : 0u;
  float mean_p = (pp->win_cnt > 0u) ? (pp->prob_sum / (float)pp->win_cnt) : 0.0f;
  if (dur >= pp->min_dur_ms && mean_p >= pp->min_mean_prob) {
    if (ev_out) {
      ev_out->start_ms  = pp->start_ms;
      ev_out->end_ms    = pp->last_active_ms;
      ev_out->peak_prob = pp->prob_peak;
      ev_out->mean_prob = mean_p;
    }
    return 1;
  }
  return 0;
}

int mstcn_postproc_step(
    mstcn_postproc_t *pp,
    uint32_t ts_ms,
    const float probs_4[4],
    mstcn_event_t *ev_out) {
  float emit[4];
  for (int k = 0; k < 4; k++) {
    float p = probs_4[k];
    if (p < 1e-6f) p = 1e-6f;
    emit[k] = logf(p);
  }
  if (!pp->initialized) {
    for (int k = 0; k < 4; k++) pp->dp[k] = emit[k];
    pp->initialized = 1u;
  } else {
    float next_dp[4];
    for (int k = 0; k < 4; k++) {
      float best = -1e30f;
      for (int prev = 0; prev < 4; prev++) {
        float sc = pp->dp[prev] - ((prev == k) ? 0.0f : pp->switch_cost);
        if (sc > best) best = sc;
      }
      next_dp[k] = best + emit[k];
    }
    /* Re-center dp to prevent float drift over 30 days of continuous operation */
    float mx = next_dp[0];
    for (int k = 1; k < 4; k++) if (next_dp[k] > mx) mx = next_dp[k];
    for (int k = 0; k < 4; k++) pp->dp[k] = next_dp[k] - mx;
  }

  int state = 0;
  float best_s = pp->dp[0];
  for (int k = 1; k < 4; k++) {
    if (pp->dp[k] > best_s) { best_s = pp->dp[k]; state = k; }
  }

  float p_sc = probs_4[3];
  int emitted = 0;
  if (state == 3) {
    if (!pp->in_bout) {
      pp->in_bout        = 1u;
      pp->start_ms       = ts_ms;
      pp->last_active_ms = ts_ms;
      pp->prob_sum       = p_sc;
      pp->prob_peak      = p_sc;
      pp->win_cnt        = 1u;
    } else if (ts_ms - pp->last_active_ms <= pp->merge_gap_ms) {
      pp->last_active_ms = ts_ms;
      pp->prob_sum      += p_sc;
      if (p_sc > pp->prob_peak) pp->prob_peak = p_sc;
      pp->win_cnt++;
    } else {
      emitted = finalize_bout(pp, ev_out);
      pp->in_bout        = 1u;
      pp->start_ms       = ts_ms;
      pp->last_active_ms = ts_ms;
      pp->prob_sum       = p_sc;
      pp->prob_peak      = p_sc;
      pp->win_cnt        = 1u;
    }
  } else if (pp->in_bout && (ts_ms - pp->last_active_ms > pp->merge_gap_ms)) {
    emitted = finalize_bout(pp, ev_out);
  }
  return emitted;
}

int mstcn_postproc_flush(mstcn_postproc_t *pp, mstcn_event_t *ev_out) {
  return finalize_bout(pp, ev_out);
}
