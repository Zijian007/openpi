# OpenPI G2 inference-time RTC

[返回入口](../README.md)

This uses the existing Pi05 checkpoint and its saved normalization statistics.
No training configuration or checkpoint weights change. Both server and client
must be updated; RTC is negotiated through `g2.policy.v3` metadata.

## GPU server

Use the same config and step directory as ordinary inference:

```bash
bash scripts/g2/deploy/serve_policy.sh \
  --policy.dir /path/to/existing/checkpoint/step \
  --port 8001 --rtc --rtc-prefix-attention-schedule exp --rtc-max-guidance-weight 10
```

Checkpoint semantics come from `assets/g2_train_config.yaml`. `configs/deploy/g2_pi05.yaml` already sets port 8001 and `server.rtc` (`prefix_attention_schedule: exp`, `soft_overlap_steps: null` to span the full remaining prefix); the flags above only override that file. Pass `--rtc-prefix-attention-schedule linear --rtc-soft-overlap-steps 5` to reproduce the legacy short-window linear baseline for A/B comparison. Deployment requires the training snapshot in `assets/g2_train_config.yaml`; checkpoints without it are rejected.

Warmup runs both ordinary and guided inference before opening the port. Metadata
advertises `rtc_supported`, `rtc_protocol`, `rtc_soft_overlap_steps`,
`rtc_prefix_attention_schedule`, `rtc_prefix_weighting=delay_plus_soft_overlap`,
and `rtc_max_guidance_weight`.
Starting with `--no-rtc` disables RTC and keeps ordinary inference;
clients that request RTC will fail explicitly rather than silently ignoring it.

## wholebody client

```bash
cd /home/agi/wholebody
MODE=smoke bash launcher/real/start_openpi_pi05_policy.sh --rtc true
bash launcher/real/start_openpi_pi05_policy.sh --profile fake --judge false --rtc true --rtc-min-delay-steps 0 --max-ticks 100
bash launcher/real/start_openpi_pi05_policy.sh --dry-run true --rtc true --rtc-min-delay-steps 0 --motion-action keep
```

Smoke checks connection/ordinary first-chunk inference. Fake uses synthetic
images; neither establishes task success. Real dry-run still opens hardware
sessions and runs the configured startup mode gate; it skips HAL publishing.

## Prefix and timing contract

The client snapshots the planned trajectory at the start of observation
acquisition, including sampler-held knots, fractional interpolation, and any
active bridge and any scheduled handover. Prefix knots use the negotiated
absolute action layout at `observation + first_target_offset_s + n * action_dt`.

The server inserts the prefix as `actions` into the same input transforms used
for training: G2 input mapping, the configured ActionCodec reference/representation,
checkpoint normalization, and model dimension padding. The default is component
delta against the current measured pose, independently of the model state space.
Grippers remain absolute. Padded time steps and action dimensions have zero
guidance weight. Nothing is subtracted or normalized on the domain controller.

Inside each flow step the endpoint estimate is `x_t - t * velocity(x_t)`. RTC
uses its full vector-Jacobian product to guide that endpoint toward the prefix;
it does not detach the velocity Jacobian. Estimated committed steps use weight
one, followed by a soft overlap controlled by `--rtc-soft-overlap-steps` (`null`
uses all remaining prefix steps `[delay, valid)`) and `--rtc-prefix-attention-schedule`
(`exp` or `linear`). The `exp` schedule applies Physical Intelligence's concave
exponential decay `w_exp = w * expm1(w) / (e - 1)` over the linear ramp `w`,
keeping guidance strong right after `delay` while releasing later steps quickly.
If a fixed integer overlap exceeds the available prefix, unavailable weights are
masked without changing the decay slope. The response's `rtc_info` reports
requested/applied overlap length and schedule. Guidance is capped by
`--rtc-max-guidance-weight`; weight one is not a hard action clamp.

The old absolute `--rtc-horizon` has been removed. Migrate to an explicit soft
width, e.g. 5; copying an old horizon of 18 into the new parameter would change
its meaning. The G2 wire fields remain unchanged.

`infer.rtc.min_delay_steps=0` (`--rtc-min-delay-steps 0`) estimates the delay from the largest of the last five measured
observation-to-inference latencies, minus the first-target offset, rounded up to
target steps plus one guard row. Targets still in the future need no locked
prefix. A positive value sets a minimum observation-to-response duration in
policy steps; the client subtracts the first-target offset when mapping it to
prefix rows. Guidance adds computation: measure latency with RTC enabled.
At arrival the client uses actual target times to drop expired rows and retain
the fractional interpolation phase, including for the first chunk. Future
chunks wait until their scheduled start while the old trajectory continues or
holds. An expired committed prefix requests fresh observation/inference; startup
timeouts and bounded holding still stop a run with no usable responses.

Client `schedule.replan_interval_steps` independently sets the nominal interval between
observation starts. With `schedule.max_chunk_steps` 50 and `replan_interval_steps` 20, refill
triggers at 30 remaining steps; elapsed steps trimmed on arrival count toward
the interval. At 30 Hz this is about 0.667 s. If inference takes longer, request
the next chunk immediately after arrival; there is only one request in flight.
The scheduler validates the interval against the resolved `max_chunk_steps`.
Setting `replan_interval_steps: null` explicitly refills at half of `max_chunk_steps` (omitting the key in a preset inherits `base.yaml`'s 20). Neither setting changes model horizon.

The wholebody OpenPI preset uses `rtc.min_delay_steps: 0` (dynamic delay estimation)
with client-side second-order `kinematic_guard`, while the server defaults to
`server.rtc.soft_overlap_steps: null`, `prefix_attention_schedule: exp`, and
`max_guidance_weight: 10.0`. These are separate controls, not a single execution horizon. Do not change `policy_hz`
independently of the checkpoint's action sampling frequency (sample_hz / stride_steps).
Per-chunk timings, RTC decisions, and handover jumps are written to `chunks.jsonl`.

## Tests

In the GPU's OpenPI environment:

```bash
uv run --extra g2 pytest -q src/openpi/models/rtc_test.py \
  src/openpi/models/rtc_sampler_test.py src/openpi/adapters/g2/tests/rtc_policy_test.py
```

These verify the guidance Jacobian and sign, JAX JIT integration through the
Flax bridge, zero-mask parity, current-pose reanchoring, quantile/z-score
normalization, and padding masks without loading a full checkpoint. Then run
the server warmup and client smoke/fake checks using the actual checkpoint.

Algorithm reference: [Physical Intelligence RTC implementation](https://github.com/Physical-Intelligence/real-time-chunking-kinetix/blob/main/src/model.py).

Additional control quantities, histories, references, and target offsets use
`g2.policy.v3`; see [Policy configuration](policy.md).
RTC prefixes always use that control quantity's full wire width and canonical coordinates,
and are encoded without applying training-label time offsets or subsampling again.
