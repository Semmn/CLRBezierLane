# Global-local flow matching (YSY 2027-01-01, design A + C of the 2026-12-15 discussion; docs/global_local/
# global_local.md): flow_lane_curvelanes_r18.py (the global stage, unchanged) + a local flow per proposal. The local
# stage reads each global proposal as a frame (16 arc points and their normals), starts on it (+ small noise in
# training), and flows one signed normal offset per arc point to the lane, looking at a strip of the stride-8 encoded
# map across the lane around its current estimate; the global query embedding and score condition it (the plan), with
# a null condition 10% of the time for classifier-free guidance on the plan (local_cfg.scale, eval-only). Lane-level
# loss only (Chamfer IoU of the refitted Bezier on the covered range), proposals matched geometrically (no score).
# Pair: flow_lane_curvelanes_r18.py (85.78 swept). Differences: the head type, local_cfg, cfg_name. One checkpoint
# gives both numbers: --cfg-options model.bbox_head.local_cfg.test_local=False is the global stage alone. The local
# loss reaches no global parameter (detach_tokens, detach_cond), so the global stage trains as in the pair.
# Needs the same prior file as the pair (flow_cfg.prior_file). Notes of the pair follow.
# Flow-matching lane head (docs/flow_lane/flow_lane.md; YSY 2026-12-04: flow matching, Ideas 1 + 2 + 3 at once, then
# break them down if it works): the BezierFormer replica (bezierformer_replica_simota_focalcost_curvelanes_r18.py,
# standard CurveLanes pipeline, 16 images on GPU 3) whose decoder is a rectified-flow x1-predictor on the Bezier control
# points. (1) Anchor-mixture prior: query i starts from component i of a Gaussian mixture fitted to the training lanes
# (flow_cfg.prior_file, tools/clrbezier/fit_lane_prior.py), paired with the GT lanes by Hungarian on the start curves.
# (2) Per-control-point noise levels (shared / independent / near-last patterns in training; rolling schedule at test:
# far end first, near end last, 3 steps). (3) Weak branches trained into the same network for guidance (encoder skip,
# near-field drop); guide_cfg.scale = 0 at test (plain sampler), sweep it eval-only.
# Pair: bezierformer_replica_simota_focalcost_curvelanes_r18.py. Differences: the head type, flow_cfg, guide_cfg,
# cfg_name. Matching: the coupling replaces SimOTA (loss_cfg.assign / cls_cost unused).
# Before training, fit the prior once (CPU, minutes):
#   python tools/clrbezier/fit_lane_prior.py configs/clrbezier/curvelanes/flow_lane_curvelanes_r18.py --images 20000

_base_ = [
    "dataset_curvelanes_clrbezier.py",
    "../../_base_/default_runtime.py",
]

default_scope = "mmdet"

custom_imports = dict(
    imports=[
        "libs.models",
        "libs.datasets",
        "libs.core.bbox",
        "libs.core.anchor",
        "libs.core.hook",
        "libs.clrbezier",
        "libs.datasets.foveation",    # the 2x pipeline's ToContextFrame
    ],
    allow_failed_imports=False,
)
cfg_name = "global_local_curvelanes_r18.py"

img_w, img_h, num_points = 800, 320, 72
model = dict(
    type="BezierFormerNet",           # libs/clrbezier/bezierformer.py: pools the 2x input to 800 x 320, no neck
    data_preprocessor=dict(
        type="DetDataPreprocessor",
        mean=[0, 0, 0],
        std=[255.0, 255.0, 255.0],
        bgr_to_rgb=False,
        batch_augments=None,
    ),
    backbone=dict(
        type="mmdet.ResNet",
        depth=18,
        num_stages=4,
        out_indices=(1, 2, 3),  # C3, C4, C5 -> [128, 256, 512] channels
        frozen_stages=-1,
        norm_cfg=dict(type="BN", requires_grad=True),
        norm_eval=False,
        style="pytorch",
        init_cfg=dict(type="Pretrained", checkpoint="torchvision://resnet18"),
    ),
    bbox_head=dict(
        type="GlobalLocalFlowHead",   # libs/clrbezier/global_local.py: FlowLaneHead + local_cfg
        in_channels=[128, 256, 512],  # backbone C3-C5
        num_queries=16,               # N_query, CurveLanes (Table VI)
        dim=128,                      # dimension of E_i, R18 (Table VI)
        img_w=img_w,                  # input 800 x 320 (Table VI)
        img_h=img_h,
        num_points=num_points,        # rows of the official test layout (72)
        enc_cfg=dict(
            num_layers=6,             # not in the paper: Deformable DETR's (6)
            num_heads=8,              # (8)
            num_points=4,             # samples per head and scale (4)
            ffn_dim=1024,             # (1024)
            dropout=0.1,              # (0.1)
        ),
        dec_cfg=dict(
            num_layers=6,             # decoder layers (Table VI) (6)
            sa_heads=8,               # self-attention heads, not in the paper (8)
            ref_points=5,             # N_ref, at t = 0, 1/4, 1/2, 3/4, 1 (Table VI) (5)
            attn_heads=8,             # curve-attention heads, not in the paper (8)
            attn_samples=5,           # N_sample per reference point, head and scale (Table VI) (5)
            ffn_dim=1024,             # not in the paper (1024)
            dropout=0.1,              # not in the paper (0.1)
            init_hidden=512,          # unused here (FlowLaneHead has no C_0 MLP; kept as the pair's)
            attn_norm="joint",        # one softmax per head over k x scales x s (Deformable DETR); the paper: "per_scale"
        ),
        loss_cfg=dict(
            n_dis=200,                # N_dis, points per curve in the Chamfer IoU (Table VI) (200)
            width_px=10.0,            # e, px of the 800 x 320 input (Table VI) (10)
            cls_weight=1.0,           # Eq. 10 sums the terms unweighted (1.0)
            loc_weight=1.0,           # (1.0)
            len_weight=1.0,           # (1.0)
            end_weight=1.0,           # (1.0)
            focal_alpha=0.25,         # (0.25)
            focal_gamma=2.0,          # (2.0)
            min_gt_len_px=8.0,        # shorter GT lanes (inside the image) are dropped, as our heads (8)
            assign="simota",          # SimOTA top-1, as the paper ("simota")
            cls_cost="focal",         # the cost's L_cls = focal positive term, as the paper ("focal_diff" = first run)
        ),
        flow_cfg=dict(
            prior_file="work_dirs/clrbezier/curvelanes/flow_lane_prior_k16.npz",   # fit_lane_prior.py's output (None:
                                      # the replica's fan of lines with prior_sigma)
            prior_sigma=0.05,         # fan prior's std (normalized), only without a prior file (0.05)
            prior_scale=1.0,          # x the prior noise of the training starts (1.0)
            couple_points=20,         # curve points of the start-to-GT pairing cost (20)
            match="prediction",       # losses match each layer's predictions as the replica (loss_cfg.assign);
                                      # "coupling": the fixed start-to-GT pairs ("prediction")
            param="velocity",         # each layer's update x (1 - t) per control point; "x1": free ("velocity")
            p_rollout=0.5,            # share of batches trained in the sampler's own states after 1 .. steps-1 steps
            time_patterns=dict(start=0.3, shared=0.3, independent=0.1, near_last=0.3),   # per-control-point noise
                                      # patterns; "start" = all t = 0, the state of the first sampling step
            t_power=1.0,              # shared / independent t = U(0, 1) ** t_power (1.0)
            far_min=0.7,              # near_last: far control points' t ~ U(far_min, 1), half of them exactly 1 (0.7)
            steps=3,                  # Euler steps at test, each one decoder pass (3)
            schedule="rolling",       # "rolling": control point c done at step finish_steps[c]; "shared": all at the end
            finish_steps=(3, 3, 2, 2),  # control points 0 (near end) .. 3 (far end) ((3, 3, 2, 2))
            sample_scale=1.0,         # x the prior noise of the test starts; 0 = the component means (1.0)
            sample_seed=0,            # test noise seed (0)
        ),
        guide_cfg=dict(
            weak="both",              # weak branches trained in: "encoder_skip", "near_drop", "both", None ("both")
            p_encoder_skip=0.1,       # share of training batches reading the backbone tokens, no encoder (0.1)
            p_near_drop=0.1,          # share of images whose queries ignore the near field in curve attention (0.1)
            near_frac=0.3,            # reference points with s < near_frac are the near field (s = 0, 0.25 of 5) (0.3)
            scale=0.0,                # guidance w at test; 0 = plain sampler; sweep eval-only (0.0)
            test_weak="encoder_skip", # the weak branch guidance uses at test ("encoder_skip")
        ),
        local_cfg=dict(
            arc_points=16,            # M arc points per proposal (uniform curve parameter) (16)
            strip_half_px=32.0,       # strip half width across the lane, px of the 800 x 320 input (32.0)
            strip_samples=11,         # W samples across the lane per arc point, 6.4 px apart (11)
            levels=(0,),              # encoded maps the strip reads: 0 = stride 8 ((0,))
            num_layers=2,             # transformer layers along the lane (2)
            num_heads=4,              # (4)
            ffn_dim=512,              # (512)
            dropout=0.1,              # (0.1)
            steps=2,                  # local Euler steps at test (2)
            noise_px=4.0,             # source noise around the proposal in training, px (4.0)
            sample_scale=0.0,         # x noise_px at test; 0 = start on the proposal (0.0)
            sample_seed=0,            # (0)
            max_offset_px=32.0,       # GT points farther across are not targets; also the clamp of d (32.0)
            min_covered=0.5,          # a proposal needs a GT point on the normals of half its arc points (0.5)
            cover_tol_px=3.0,         # + half the GT point spacing: how close to the normal line counts (3.0)
            p_uncond=0.1,             # null plan condition in training, per proposal (0.1)
            scale=0.0,                # CFG w on the plan at test; sweep eval-only (0.0)
            detach_cond=True,         # the condition (global embedding, score) is read without gradient (True)
            detach_tokens=True,       # the strip reads the encoded map without gradient: the local loss trains
                                      # only the local network, the global stage gets the pair's gradients (True)
            train_proposals="sampler",  # train on the global test sampler's output (no grad) ("sampler")
            loss_weight=1.0,          # loss_local = weight x (1 - Chamfer IoU) (1.0)
            loss_points=64,           # curve / GT samples in that Chamfer IoU (64)
            test_local=True,          # False: the global stage alone (same checkpoint) (True)
        ),
    ),
    test_cfg=dict(
        conf_threshold=0.50,
        use_nms=False,
        as_lanes=True,
        extend_bottom=True,           # as flip: the same test path
        nms_thres=15,
        nms_topk=16,                  # NMS-free: at most this many lanes per image
        ori_img_w=1,
        ori_img_h=1,
        cut_height=0,
        output="rows",                # "rows": the official 72-row layout (flip's path); "points": dense curve points
        out_points=100,               # curve samples for output "points" (100)
    ),
)

# flip's schedule (BezierFormer's Table VI): 24 epochs, AdamW 1e-4 (backbone 0.1x), poly decay, clip 35.
total_epochs = 24
checkpoint_config = dict(interval=total_epochs)
train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=total_epochs, val_interval=3)
val_cfg = dict(type="ValLoop")
test_cfg = dict(type="TestLoop")

# 16 images on 1 GPU per step, one step per update: 16 per update, as the flip config's 4 x 4 GPUs. (Out of memory:
# batch_size 8 with accumulative_counts 2; BN then sees 8.)
train_dataloader = dict(batch_size=16)
sync_bn = "torch"  # unused on 1 GPU (mmengine reverts it to BN over the 16 images)
randomness = dict(seed=0, deterministic=True)
optim_wrapper = dict(
    type="OptimWrapper",
    optimizer=dict(type="AdamW", lr=1e-4, weight_decay=1e-4),
    paramwise_cfg=dict(custom_keys={"backbone": dict(lr_mult=0.1)}),
    clip_grad=dict(max_norm=35, norm_type=2),
    accumulative_counts=1,
)
custom_hooks = [dict(type="LossSpikeHook", factor=2.0)]
log_processor = dict(
    type="LogProcessor", window_size=50, by_epoch=True,
    custom_cfg=[dict(data_src="grad_norm", method_name="max", window_size=50,
                     log_name="grad_norm_max")])
# Poly decay per iteration: lr = (base - 1e-5) * (1 - t / T) ** 2 + 1e-5, no warmup (eta_min absolute for every group).
param_scheduler = [
    dict(type="PolyLR", power=2.0, eta_min=1e-5, begin=0, end=total_epochs,
         by_epoch=True, convert_to_iter_based=True),
]
log_config = dict(
    hooks=[
        dict(type="TextLoggerHook"),
        dict(type="TensorboardLoggerHookEpoch"),
    ]
)
