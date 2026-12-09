"""Batched, dimension-generalized signed R1-iso, checked against the Phase 2 step."""
import torch
from torch import nn

def face_mask(free):
    masks = []
    for axis in range(1, free.ndim):
        valid = free * free.roll(-1, axis)
        valid.select(axis, valid.shape[axis] - 1).zero_()
        masks.append(valid)
    return torch.stack(masks, dim=1)

class IsoRule(nn.Module):
    def __init__(self, dimension, features=1):
        super().__init__()
        self.dimension = dimension
        faces = torch.arange(2 * dimension)
        source = faces.repeat(2)
        self.register_buffer("allowed", faces[:, None] != source)
        self.register_buffer("classes", ((faces[:, None] ^ 1) != source).long()
                             + 2 * (torch.arange(4 * dimension) // (2 * dimension)))
        self.aiso = nn.Parameter(torch.randn(4) * 0.2)
        self.kap = nn.Parameter(torch.randn(features + 1) * 0.1)

    def forward(self, gates, mass, inputs, valid, params=None):
        aiso, kap = (self.aiso, self.kap) if params is None else params
        views = []
        for axis, gate in enumerate(gates.unbind(1), 1):
            views.extend((gate, -gate.roll(1, axis)))
        signed = torch.stack(views, 1)
        outflow = signed.relu()
        views = torch.cat((outflow, (-signed).relu()), 1)
        weights = aiso[..., self.classes] * self.allowed
        drive = (weights @ views.flatten(2)).reshape_as(signed)
        fields = torch.cat((mass[:, None], inputs), 1)
        potential = (kap[..., None, :] @ fields.flatten(2)).reshape_as(mass)
        currents = outflow / outflow.sum(1, keepdim=True).clamp_min(1) * mass[:, None]
        next_mass = mass - currents.sum(1)
        new_gates = []
        for a in range(self.dimension):
            axis = a + 1
            fold = 0.5 * (drive[:, 2*a] - drive[:, 2*a+1].roll(-1, axis))
            new_gates.append((potential - potential.roll(-1, axis) + fold).tanh())
            next_mass = next_mass + currents[:, 2*a].roll(1, axis) + currents[:, 2*a+1].roll(-1, axis)
        return valid * (gates + torch.stack(new_gates, 1)) * 0.5, next_mass

class AlgorithmAdapter(nn.Module):
    """One- or two-dimensional CIN. A learned local readout returns two logits per site."""
    def __init__(self, dimension):
        super().__init__()
        self.dimension = dimension
        channels = 1 if dimension == 1 else 3
        self.rule = IsoRule(dimension, channels)
        self.readout = nn.Linear(channels + dimension + 1, 2)

    def forward(self, x, iters_to_do):
        if self.dimension == 1:
            mass = x[:, 0]
            free = torch.ones_like(mass)
        else:
            free = x.amax(1)
            mass = ((x[:, 1] == 1) & (x.sum(1) == 1)).to(x.dtype)
        valid = face_mask(free)
        gates = torch.zeros_like(valid)
        curve = []
        for _ in range(iters_to_do):
            gates, mass = self.rule(gates, mass, x, valid)
            features = torch.cat((x, mass[:, None], gates), 1).movedim(1, -1)
            logits = self.readout(features).movedim(-1, 1)
            curve.append(logits)
        if self.training:
            return logits, (gates, mass)
        return torch.stack(curve, 1)
