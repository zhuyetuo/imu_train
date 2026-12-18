#ifndef TINY_MSTCN_INT8_H
#define TINY_MSTCN_INT8_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MSTCN_IN_CH      7
#define MSTCN_IN_LEN     50   /* 2.0s @ 25Hz */
#define MSTCN_FEAT_LEN   25   /* after stem stride=2 */
#define MSTCN_MAX_CH     80   /* supports n(24), s(32), m(56), l(80) */
#define MSTCN_MAX_CLS    9

typedef struct {
  int dilation;
  int pad_left;
  const int8_t  *dw_w;
  const int32_t *dw_b;
  const int32_t *dw_m;
  const int8_t  *dw_r;
  const int8_t  *pw_w;
  const int32_t *pw_b;
  const int32_t *pw_m;
  const int8_t  *pw_r;
} mstcn_ds_block_t;

typedef struct {
  int d1;
  int d2;
  int n_classes;
  int n_layers1;
  int n_layers2;
  const float   *ch_mean;
  const float   *ch_std;
  const float   *focus_w;

  const int8_t  *stem_w;
  const int32_t *stem_b;
  const int32_t *stem_m;
  const int8_t  *stem_r;

  const int8_t  *s1_proj_w;
  const int32_t *s1_proj_b;
  const int32_t *s1_proj_m;
  const int8_t  *s1_proj_r;
  const mstcn_ds_block_t *s1_blocks;
  const int8_t  *s1_head_w;
  const int32_t *s1_head_b;
  const float   *s1_head_scale;

  const int8_t  *s2_proj_w;
  const int32_t *s2_proj_b;
  const int32_t *s2_proj_m;
  const int8_t  *s2_proj_r;
  const mstcn_ds_block_t *s2_blocks;
  const int8_t  *s2_head_w;
  const int32_t *s2_head_b;
  const float   *s2_head_scale;
} mstcn_model_t;

/* Reusable static RAM arena (~5.9 KB total for Tiny-MSTCN-l!) */
typedef struct {
  int8_t  x_q[MSTCN_IN_CH * MSTCN_IN_LEN];        /* 350 B */
  uint8_t buf_a[MSTCN_MAX_CH * MSTCN_FEAT_LEN];   /* 2000 B */
  uint8_t buf_b[MSTCN_MAX_CH * MSTCN_FEAT_LEN];   /* 2000 B */
  float   logits1[MSTCN_MAX_CLS * MSTCN_FEAT_LEN];/* 900 B */
  uint8_t probs1_q[MSTCN_MAX_CLS * MSTCN_FEAT_LEN];/* 225 B */
  float   logits2[MSTCN_MAX_CLS * MSTCN_FEAT_LEN];/* 900 B */
} mstcn_arena_t;

/*
 * Run full-int8 inference on one 2.0s 25Hz window.
 *   x_in_50x7 : float[50 * 7] row-major (t=0..49, ch=0..6, unnormalized inv_pose 7ch)
 *   arena     : caller-provided static workspace (~6.4 KB)
 *   out_logits: float[n_classes] raw logits (after tail-focus pooling)
 *   out_probs : optional float[n_classes] softmax probabilities (pass NULL if not needed)
 * Returns argmax class index (3 = 抓挠).
 */
int mstcn_infer_int8(
    const mstcn_model_t *m,
    const float *x_in_50x7,
    mstcn_arena_t *arena,
    float *out_logits,
    float *out_probs);


/* --------------------------------------------------------------------------
 * 4-State Streaming Viterbi + Scratch Event Post-Processor (~72 bytes RAM)
 * Matches server viterbi_strict (switch_cost=3.0, gap_merge=1.0s, mean>=0.70)
 * -------------------------------------------------------------------------- */
typedef struct {
  uint32_t start_ms;   /* confirmed scratch start timestamp (ms) */
  uint32_t end_ms;     /* confirmed scratch end timestamp (ms)   */
  float    peak_prob;  /* max scratch prob within event          */
  float    mean_prob;  /* mean scratch prob within event         */
} mstcn_event_t;       /* 16 bytes — pack directly into BLE batch */

typedef struct {
  float    dp[4];          /* 4-state Viterbi log-score (re-centered each step) */
  float    switch_cost;    /* default 3.0f (log-penalty on state switch)        */
  float    min_mean_prob;  /* default 0.70f (strict scratch quality gate)       */
  uint32_t merge_gap_ms;   /* default 1000 ms (bridge brief dips <= 1.0s)       */
  uint32_t min_dur_ms;     /* default 1200 ms (reject <1.2s spikes)             */
  uint32_t start_ms;
  uint32_t last_active_ms;
  float    prob_sum;
  float    prob_peak;
  uint16_t win_cnt;
  uint8_t  in_bout;
  uint8_t  initialized;
} mstcn_postproc_t;

void mstcn_postproc_init(mstcn_postproc_t *pp);

/* Feed one window's probs_4[4] (index 3 = scratch) at window center ts_ms.
 * Returns 1 when a confirmed scratch event closes and populates *ev_out; else 0. */
int mstcn_postproc_step(
    mstcn_postproc_t *pp,
    uint32_t ts_ms,
    const float probs_4[4],
    mstcn_event_t *ev_out);

/* Flush any open scratch bout at end of recording. Returns 1 if emitted. */
int mstcn_postproc_flush(mstcn_postproc_t *pp, mstcn_event_t *ev_out);

#ifdef __cplusplus
}
#endif
#endif
