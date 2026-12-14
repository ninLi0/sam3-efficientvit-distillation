"""Fit only the box corner embeddings, with and without COCO replay."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

import common as C
import data as D
from box_inference import BoxModel
from replay_data import DATA, cache_teacher, normalized_image, prompts, selected
from train import forward_batched, lr_factor, step_loss
from retention import camo_scores, coco_scores, coco_mean, digest, pilot_score, write_json

STEPS = 2000
REPLAY_BATCH = 4
LOSS_WEIGHT = 1.0
NAMES = {f"prompt_encoder.point_embeddings.{i}.weight" for i in (2, 3)}


def replay_schedule(size, seed):
    if size < REPLAY_BATCH:
        raise ValueError("Replay pool is smaller than one batch")
    rng = np.random.default_rng(seed)
    draws = []
    while len(draws) < STEPS:
        order = rng.permutation(size)
        draws.extend(order[start:start + REPLAY_BATCH].tolist()
                     for start in range(0, size - REPLAY_BATCH + 1, REPLAY_BATCH))
    return draws[:STEPS]


def replay_target_loss(logits, quality, entries, mode):
    device = logits.device
    target = torch.stack([entry[f"{mode}_logits"] for entry in entries]).to(device=device, dtype=torch.float32)
    teacher_iou = torch.tensor([entry[f"{mode}_iou"] for entry in entries], dtype=torch.float32, device=device)
    rows = torch.arange(256, device=device)[None, :, None] * 2
    cols = torch.arange(256, device=device)[None, None, :] * 2
    shape = torch.tensor([entry["image"].shape[:2] for entry in entries], device=device)
    valid = (rows < shape[:, 0, None, None]) & (cols < shape[:, 1, None, None])
    # KL between Bernoulli mask probabilities at the native decoder resolution.
    teacher_probs = target.sigmoid()
    loss = (F.binary_cross_entropy_with_logits(logits.float(), teacher_probs, reduction="none")
            - F.binary_cross_entropy_with_logits(target, teacher_probs, reduction="none"))
    per_image = (loss * valid).sum(dim=(1, 2)) / valid.sum(dim=(1, 2))
    return per_image.mean() + F.mse_loss(quality.float(), teacher_iou)


def replay_step(model, entries, domain, active):
    images = torch.stack([normalized_image(entry["image"], "cuda") for entry in entries])
    boxes, clicks = prompts(entries, "cuda")
    has_gradient = any((domain, mode) in active for mode in ("box", "click"))
    losses = {}
    with torch.set_grad_enabled(has_gradient):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            embedding = model.image_encoder(images)
        total = None
        for mode, box, point in (("box", boxes, None), ("click", None, clicks)):
            # Inactive branches run the same forwards and loss measurements without
            # adding their gradients or holding unnecessary activations.
            enabled = (domain, mode) in active
            with torch.set_grad_enabled(enabled):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    predictions = forward_batched(model, images, box, True, points=point, embedding=embedding)
                loss = replay_target_loss(*selected(*predictions), entries, mode)
                losses[mode] = float(loss.detach())
                if enabled:
                    total = loss if total is None else total + loss
        if total is not None:
            (LOSS_WEIGHT * total).backward()
    return losses


def score(box_model, path, label):
    pilot = camo_scores(box_model, 'pilot')
    rows, ids = coco_scores(box_model, 'calibrate')
    summary = {'pilot': pilot_score(pilot), **coco_mean(rows)}
    assert len(ids) == 400 and summary['instances'] == 3078
    write_json(path / (label + '.json'), dict(summary=summary, pilot=pilot, coco=rows))
    print(label, summary, flush=True)
    return summary, rows


def train_arm(arm, root):
    plan = {"seed": 1, "lr": .001, "steps": STEPS, "batch_size": 16}
    targets_path = root / "targets.pt"
    seed = plan["seed"]
    with_replay = arm == "corners-replay"
    path = root / arm
    path.mkdir(exist_ok=False)
    device = torch.cuda.get_device_name()
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    assert D.CACHE.is_file()
    cache = torch.load(targets_path, map_location='cpu', weights_only=True)
    assert cache['released_sha256'] == digest(C.L0_CKPT)
    assert cache['manifest_sha256'] == digest(DATA / 'manifest.json')
    general = cache['general']
    assert len(general) == 384
    schedules = replay_schedule(384, seed + 81721)
    split = json.loads(C.SPLIT.read_text())
    assert len(split['human']) == 500 and len(split['box_only']) == 2238
    pool = [(i,'human') for i in split['human']] + [(i,'sam3') for i in split['box_only']]
    items = D.load_cache()
    cfg = dict(arm=arm, plan=plan, device=device, pytorch=str(torch.__version__),
               released_sha256=cache['released_sha256'], replay_sha256=digest(targets_path),
               manifest_sha256=cache['manifest_sha256'], split_sha256=digest(C.SPLIT),
               training_sha256=digest(D.CACHE), script_sha256=digest(Path(__file__)))
    write_json(path / 'config.json', cfg)
    box_model = BoxModel()
    model = box_model.model.eval().requires_grad_(False)
    ref = {n: t.detach().clone() for n,t in model.state_dict().items()}
    params = [p.requires_grad_(True) for n,p in model.named_parameters() if n in NAMES]
    assert sum(p.numel() for p in params) == 512
    assert not any(m.training for m in model.modules())
    opt = torch.optim.AdamW(params, lr=plan['lr'], weight_decay=0.)
    steps, batch_size = plan['steps'], plan['batch_size']
    order, pos, logs = [], 0, []
    draw_hash = hashlib.sha256()
    print('Training', arm, device, flush=True)
    started = time.monotonic()
    for step in range(steps):
        if pos + batch_size > len(order):
            order, pos = rng.permutation(len(pool)).tolist(), 0
        ids, sources = zip(*(pool[i] for i in order[pos:pos+batch_size]))
        pos += batch_size
        imgs, targets, lows, boxes, valid = D.make_batch(items, ids, sources, rng)
        soft = torch.zeros(batch_size, device='cuda', dtype=torch.bool)
        multi = bool(rng.random() < .5)
        draw_hash.update(json.dumps([ids,sources,multi,schedules[step]]).encode())
        opt.param_groups[0]['lr'] = plan['lr'] * lr_factor(step, steps, 100)
        opt.zero_grad(set_to_none=True)
        loss, _ = step_loss(model, imgs, targets, lows, boxes, valid, soft, multi, 2.)
        loss.backward()
        if step == 0:
            assert all(p.grad is not None and p.grad.norm() > 0 for p in params)
        aux = replay_step(model, [general[i] for i in schedules[step]], 'general',
                          {('general','box')} if with_replay else set())
        norm = torch.nn.utils.clip_grad_norm_(params, 2., error_if_nonfinite=True)
        opt.step()
        if step == 0 or (step+1) % 250 == 0:
            logs.append(dict(step=step+1, loss=loss.item(), replay_box=aux['box'],
                             grad=float(norm), seconds=time.monotonic()-started))
            print(logs[-1], flush=True)
    changed = {n for n,t in model.state_dict().items() if not torch.equal(t,ref[n])}
    assert changed == NAMES, changed
    tuned = {n: model.state_dict()[n].cpu().clone() for n in NAMES}
    assert all(t.isfinite().all() for t in tuned.values())
    torch.save(tuned, path/'corners.pt')
    write_json(path/'training.json', dict(changed=sorted(changed), logs=logs, draws=draw_hash.hexdigest()))
    model.requires_grad_(False)
    model.load_state_dict(ref)
    before, b_rows = score(box_model, path, 'released')
    model.load_state_dict({**ref, **tuned})
    after, a_rows = score(box_model, path, 'adapted')
    assert [r[:2] for r in b_rows] == [r[:2] for r in a_rows]
    delta = {k: after[k]-before[k] for k in ('pilot','box','one_click')}
    same = sum(a[3] == b[3] for a,b in zip(a_rows,b_rows))
    outcome = dict(arm=arm, before=before, after=after, delta=delta, identical_click_sums=same,
                   passed=delta['pilot'] > 0 and delta['box'] >= 0 and delta['one_click'] >= 0)
    print(outcome, flush=True)
    write_json(path/'summary.json', outcome)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    cache_teacher(args.out / "targets.pt")
    for arm in ("corners", "corners-replay"):
        train_arm(arm, args.out)
    records = [json.loads((args.out / arm / "training.json").read_text())
               for arm in ("corners", "corners-replay")]
    if records[0]["draws"] != records[1]["draws"]:
        raise ValueError("The two runs used different training draws")


if __name__ == "__main__":
    main()
