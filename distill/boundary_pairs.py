"""Boundary-local pair supervision for the teacher-labeled training images."""

import torch
import torch.nn.functional as F

PAIR_COUNT = 768
BOUNDARY_RADIUS = 3
NEIGHBOR_RADIUS = 8


class BoundaryPairs:
    def __init__(self, seed, device="cuda"):
        self.rng = torch.Generator(device=device).manual_seed(seed)

    @torch.no_grad()
    def sample(self, teacher, valid, tau):
        # A boundary needs real foreground and background. Ignore padding.
        p = torch.nan_to_num(teacher.float().div(tau)).sigmoid()
        foreground = (p > 0.5) & valid
        background = (p <= 0.5) & valid
        kernel = 2 * BOUNDARY_RADIUS + 1
        nearby_foreground = F.max_pool2d(foreground.float(), kernel, stride=1, padding=BOUNDARY_RADIUS) > 0
        nearby_background = F.max_pool2d(background.float(), kernel, stride=1, padding=BOUNDARY_RADIUS) > 0
        band = ((nearby_foreground & nearby_background) & valid).flatten(1)
        weights = torch.where(band.any(1, keepdim=True), band, valid.flatten(1)).float()
        first = torch.multinomial(weights, PAIR_COUNT, replacement=True, generator=self.rng)
        height, width = teacher.shape[-2:]
        radius = NEIGHBOR_RADIUS
        offset = torch.randint(-radius, radius + 1, (*first.shape, 2), device=teacher.device, generator=self.rng)
        dy, dx = offset.unbind(-1)
        x, y = first % width + dx, first // width + dy
        inside = (0 <= x) & (x < width) & (0 <= y) & (y < height)
        second = y.clamp(0, height - 1) * width + x.clamp(0, width - 1)
        use = inside & valid.flatten(1).gather(1, second) & band.gather(1, first) & (first != second)
        flat = p.flatten(1)
        p1, p2 = flat.gather(1, first), flat.gather(1, second)
        same = p1 * p2 + (1 - p1) * (1 - p2)
        return first, second, use, same

    def loss(self, student, teacher, valid, tau):
        first, second, use, same = self.sample(teacher, valid, tau)
        scaled = student.float().div(tau).flatten(1)
        z1, z2 = scaled.gather(1, first), scaled.gather(1, second)
        fg1, bg1, fg2, bg2 = F.logsigmoid(z1), F.logsigmoid(-z1), F.logsigmoid(z2), F.logsigmoid(-z2)
        log_same = torch.logaddexp(fg1 + fg2, bg1 + bg2)
        log_different = torch.logaddexp(fg1 + bg2, bg1 + fg2)
        target_entropy = -(torch.special.xlogy(same, same) + torch.special.xlogy(1 - same, 1 - same))
        divergence = -same * log_same - (1 - same) * log_different - target_entropy
        return tau**2 * (divergence * use).sum() / use.sum().clamp_min(1)
